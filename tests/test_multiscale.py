"""Q4a : fusion des échelles, prédictions au format Ultralytics, filtre D40 sur Kent, règle de décision."""

import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from roadshift.eval.compare import compare  # noqa: E402
from roadshift.eval.metrics import load_predictions  # noqa: E402
from roadshift.eval.report import report  # noqa: E402
from roadshift.serve.detector import Detector  # noqa: E402
from roadshift.serve.multiscale import (  # noqa: E402
    decide,
    fuse,
    latency_summary,
    plot_comparisons,
    predict_dataset,
    to_ultralytics,
)
from tests.tiny_yolo import tiny_yolo_onnx  # noqa: E402


def _d(c, box, s):
    return {"class_id": c, "label": "x", "score": s, "box": box}


def test_fuse_is_class_aware_nms_across_scales():
    s1 = [_d(2, [0, 0, 100, 100], 0.6), _d(0, [0, 0, 100, 100], 0.5)]
    s2 = [_d(2, [2, 2, 100, 100], 0.9), _d(2, [300, 300, 400, 400], 0.3)]
    out = fuse([s1, s2], iou=0.7)
    assert [(d["class_id"], d["score"]) for d in out] == [(2, 0.9), (0, 0.5), (2, 0.3)]  # le doublon D20 à 0,6 part
    assert fuse([[], []]) == [] and len(fuse([s1, s2], max_det=1)) == 1


def test_to_ultralytics_roundtrip():
    preds = to_ultralytics("Kent_001", [_d(3, [10, 20, 50, 80], 0.4)])
    assert preds == [{"image_id": "Kent_001", "category_id": 4, "score": 0.4, "bbox": [10, 20, 40, 60]}]


@pytest.fixture
def dataset(tmp_path):
    """Images 640x640 : la sortie du mini-modèle tombe dans l'image sans letterbox."""
    data = tmp_path / "data"
    rows = ["country,stem,out_width,out_height"]
    for tag, country, n in (("source_val", "Japan", 3), ("source_test", "Japan", 2), ("test_Kent", "Kent", 2)):
        rels = []
        for k in range(n):
            stem = f"{country}_{tag[:4]}{k}"
            (data / "images" / country).mkdir(parents=True, exist_ok=True)
            (data / "labels" / country).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (640, 640), (90, 90, 90)).save(data / "images" / country / f"{stem}.jpg")
            label = "3 0.15625 0.15625 0.0625 0.0625\n" if country == "Kent" else "2 0.5 0.5 0.2 0.1\n"
            (data / "labels" / country / f"{stem}.txt").write_text(label)
            rels.append(f"./images/{country}/{stem}.jpg")
            rows.append(f"{country},{stem},640,640")
        (data / f"list_{tag}.txt").write_text("\n".join(rels) + "\n")
    (data / "manifest.csv").write_text("\n".join(rows) + "\n")
    return data


def test_predict_dataset_end_to_end(tmp_path, dataset):
    det = Detector(tiny_yolo_onnx(tmp_path / "tiny.onnx"))
    out = predict_dataset(det, dataset, ["source_val", "source_test", "test_Kent"], tmp_path / "runs",
                          only_classes={"test_Kent": [3]})  # fmt: skip
    single = load_predictions(out / "single" / "eval_source_test" / "predictions.json")
    multi = load_predictions(out / "multi" / "eval_source_test" / "predictions.json")
    # échelle 1 : D20 (0,9), D00 (0,7), D40 (0,1) ; la 2e D20 est supprimée par la NMS
    assert sorted(single["Japan_sour0"][0].tolist()) == [0, 2, 3]
    assert len(multi["Japan_sour0"][0]) > len(single["Japan_sour0"][0])  # boîtes des échelles 0,5 et 0,25 en plus
    kent = json.loads((out / "multi" / "eval_test_Kent" / "predictions.json").read_text())
    assert kent and {p["category_id"] for p in kent} == {4}  # seule D40 sur Kent
    lat = latency_summary(out / "timings.csv")
    assert lat["n_images"] == 7 and lat["multi_ms_median"] >= lat["single_ms_median"]

    rows = {r["eval"]: r for r in report(out / "single", dataset, "single", n_boot=20)}
    assert rows["source_test"]["recall"] == 1.0  # la D20 plantée coïncide avec l'annotation
    runs = {"multi": out / "multi", "single": out / "single"}
    mets = ("mAP50", "precision", "recall")
    cmp = compare(
        runs, dataset, ["source_test", "test_Kent"], "test_Kent", 20, pairs=[("multi", "single")], metrics=mets
    )
    assert {(r["eval"], r["metric"]) for r in cmp if r["comparison"] == "model_paired"} == {
        (t, m) for t in ("source_test", "test_Kent") for m in ("mAP50", "precision", "recall")}  # fmt: skip


def _row(ev, metric, lo, hi):
    return {"comparison": "model_paired", "eval": ev, "metric": metric, "lo": lo, "hi": hi}


@pytest.mark.parametrize(("kent_lo", "us_prec_hi", "adopt"), [(0.01, 0.02, True), (-0.01, 0.02, False),
                                                              (0.01, -0.001, False)])  # fmt: skip
def test_decide(kent_lo, us_prec_hi, adopt):
    rows = [_row("test_Kent", "recall", kent_lo, 0.2)]
    for t in ("source_test", "test_United_States"):
        rows += [_row(t, "mAP50", -0.01, 0.01), _row(t, "precision", -0.03, 0.01)]
    rows[-1] = _row("test_United_States", "precision", -0.05, us_prec_hi)
    d = decide(rows)
    assert d["adopt"] is adopt
    assert d["significant_drops"] == ([] if us_prec_hi > 0 else ["test_United_States/precision"])


def test_single_is_scale_one(tmp_path, dataset):
    det = Detector(tiny_yolo_onnx(tmp_path / "tiny.onnx"))
    out = predict_dataset(det, dataset, ["source_test"], tmp_path / "r", scales=(1.0,))
    a = (out / "single" / "eval_source_test" / "predictions.json").read_text()
    b = (out / "multi" / "eval_source_test" / "predictions.json").read_text()
    assert a == b  # une seule échelle : les deux méthodes coïncident
    with pytest.raises(ValueError):
        predict_dataset(det, dataset, ["source_test"], tmp_path / "r2", scales=(0.5, 1.0))
    assert np.isfinite(latency_summary(out / "timings.csv", scales=(1.0,))["single_ms_median"])


def test_plot_comparisons(tmp_path):
    pytest.importorskip("matplotlib")
    f = tmp_path / "cmp.csv"
    f.write_text(
        "comparison,eval,metric,diff,lo,hi\nmodel_paired,test_Kent,recall,0.2,0.16,0.25\n"
        "model_paired,source_test,precision,-0.08,-0.1,-0.07\ntarget_minus_source,x,recall,0,0,0\n"
    )
    assert plot_comparisons(f, tmp_path / "out.png").stat().st_size > 0
