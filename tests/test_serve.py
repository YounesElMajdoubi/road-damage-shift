"""Service d'inférence : détecteur numpy, API FastAPI, dessin de la démo.

Le vrai modèle (38 Mo) n'est pas dans le dépôt : un mini-modèle ONNX imite la sortie de YOLO11 ([1, 8, 8400])
avec des boîtes plantées à des positions connues.
"""

import io

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("cv2")

from roadshift.serve.detector import Detector, letterbox, postprocess  # noqa: E402
from tests.tiny_yolo import planted as _planted  # noqa: E402
from tests.tiny_yolo import tiny_yolo_onnx  # noqa: E402


@pytest.fixture
def model_path(tmp_path):
    return tiny_yolo_onnx(tmp_path / "tiny.onnx")


@pytest.mark.parametrize("hw", [(600, 600), (480, 640), (1000, 600)])
def test_detector_maps_planted_boxes_back_to_the_image(model_path, hw):
    h, w = hw
    det = Detector(model_path)
    out = det.predict(np.zeros((h, w, 3), np.uint8))
    assert [(d["label"], d["score"]) for d in out["detections"]] == [("D20", 0.9), ("D00", 0.7)]
    r = min(640 / h, 640 / w)
    nw, nh = round(w * r), round(h * r)
    left, top = round((640 - nw) / 2 - 0.1), round((640 - nh) / 2 - 0.1)
    want = [(256 - left) / (nw / w), (288 - top) / (nh / h), (384 - left) / (nw / w), (352 - top) / (nh / h)]
    np.testing.assert_allclose(out["detections"][0]["box"], want, atol=0.06)
    assert out["image_size"] == [w, h]


def test_letterbox_shape_padding_and_ratio():
    lb = letterbox(np.full((300, 600, 3), 255, np.uint8), 640)
    assert lb.tensor.shape == (1, 3, 640, 640) and lb.pad == (0, 160) and lb.ratio == (640 / 600, 320 / 300)
    assert lb.tensor[0, :, 0, 0] == pytest.approx(114 / 255) and lb.tensor[0, :, 320, 320] == pytest.approx(1.0)


def test_postprocess_threshold_and_max_det():
    out = _planted()[0]
    lb = letterbox(np.zeros((640, 640, 3), np.uint8))
    cls, _, sc = postprocess(out, lb, (640, 640), conf=0.05)
    assert cls.tolist() == [2, 0, 3] and sc.tolist() == pytest.approx([0.9, 0.7, 0.1])
    assert len(postprocess(out, lb, (640, 640), conf=0.05, max_det=1)[0]) == 1
    assert len(postprocess(out, lb, (640, 640), conf=0.95)[0]) == 0


def test_detector_matches_ultralytics_on_the_tiny_model(model_path):
    """Équivalence avec Ultralytics (si installé) ; vérifiée aussi sur le vrai modèle, voir le README."""
    yolo = pytest.importorskip("ultralytics").YOLO
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    r = yolo(model_path, task="detect").predict(img[:, :, ::-1].copy(), conf=0.05, iou=0.7, verbose=False)[0]
    ours = Detector(model_path).predict(img, conf=0.05)["detections"]
    np.testing.assert_allclose([d["box"] for d in ours], r.boxes.xyxy.numpy(), atol=0.06)
    assert [d["class_id"] for d in ours] == r.boxes.cls.numpy().astype(int).tolist()


# --------------------------------------------------------------------------- API


@pytest.fixture
def client(model_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from roadshift.serve import api

    monkeypatch.setenv("ROADSHIFT_MODEL", model_path)
    api.get_detector.cache_clear()
    api.model_sha256.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api.get_detector.cache_clear()
    api.model_sha256.cache_clear()


def _jpeg(w=600, h=600) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def test_api_health_model_and_predict(client):
    assert client.get("/health").json() == {"status": "ok", "model": "tiny.onnx"}
    info = client.get("/model").json()
    assert info["classes"]["D40"] == "nid-de-poule" and info["default_conf"] == 0.18 and len(info["sha256"]) == 64
    r = client.post("/predict", files={"file": ("route.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "route.jpg" and body["image_size"] == [600, 600]
    labels = [(d["label"], d["description"]) for d in body["detections"]]
    assert labels == [("D20", "faïençage"), ("D00", "fissure longitudinale")]
    low = client.post("/predict?conf=0.05", files={"file": ("r.jpg", _jpeg(), "image/jpeg")}).json()
    assert len(low["detections"]) == 3


def test_api_rejects_bad_inputs(client, monkeypatch):
    assert client.post("/predict", files={"file": ("x.jpg", b"pas une image", "image/jpeg")}).status_code == 400
    assert client.post("/predict?conf=1.5", files={"file": ("r.jpg", _jpeg(), "image/jpeg")}).status_code == 422
    assert client.post("/predict").status_code == 422
    monkeypatch.setenv("ROADSHIFT_MAX_MB", "0.0001")
    assert client.post("/predict", files={"file": ("r.jpg", _jpeg(), "image/jpeg")}).status_code == 413


def test_api_fails_fast_when_the_model_is_missing(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from roadshift.serve import api

    monkeypatch.setenv("ROADSHIFT_MODEL", str(tmp_path / "absent.onnx"))
    api.get_detector.cache_clear()
    with pytest.raises(RuntimeError, match="modèle introuvable"):
        api.get_detector()
    api.get_detector.cache_clear()


def test_annotate_draws_without_touching_the_input():
    pytest.importorskip("fastapi")
    from roadshift.serve.demo import annotate, rows

    img = np.zeros((200, 300, 3), np.uint8)
    dets = [{"label": "D40", "score": 0.91, "box": [20, 40, 120, 160]}]
    out = np.asarray(annotate(img, dets))
    assert img.sum() == 0 and out.sum() > 0 and out.shape == img.shape
    assert rows(dets) == [["D40", "nid-de-poule", 0.91]]


def test_labels_of_overlapping_boxes_do_not_overlap():
    pytest.importorskip("fastapi")
    from roadshift.serve.demo import place_labels

    boxes = [[60, 60, 180, 120], [62, 62, 182, 122], [300, 10, 350, 40], [0, 0, 50, 50]]
    rects = place_labels(boxes, [(60, 16)] * 4)
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]), (a, b)
    assert rects[0] == (60, 44, 120, 60)  # juste au-dessus de la boîte
    assert rects[2] == (300, 0, 360, 16) and rects[3][1] >= 0  # bornées en haut de l'image
