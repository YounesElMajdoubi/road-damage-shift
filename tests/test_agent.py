"""Agent de rapport d'inspection : faits, vérification du texte, graphe LangGraph (faux modèles de langage)."""

import json

import pytest

from roadshift.agent.facts import aggregate, allowed_numbers, fallback_summary, read_exif, verify


def _det(label, score):
    return {"label": label, "score": score, "class_id": 0, "box": [0, 0, 10, 10]}


RESULTS = [
    {"name": "img_003.jpg", "detections": [_det("D00", 0.5)], "taken_at": None},
    {"name": "img_001.jpg", "detections": [], "taken_at": None},
    {"name": "img_002.jpg", "detections": [_det("D40", 0.3), _det("D00", 0.81), _det("D10", 0.4)], "taken_at": None},
    {"name": "img_004.jpg", "detections": [_det("D40", 0.2)], "taken_at": None},
]


def _dated(results):
    """Dates dans l'ordre des noms : même ordre que le tri par nom."""
    return [dict(r, taken_at=f"2026-12-01T10:00:{r['name'][4:7]}") for r in results]


def test_aggregate_counts_segments_and_priority():
    f = aggregate(_dated(RESULTS), conf=0.18, segment_size=3)
    assert f["n_images"] == 4 and f["n_detections"] == 5 and f["images_with_damage"] == 3
    assert f["pct_images_with_damage"] == 75 and f["order"] == "date"
    assert f["totals"] == {"D00": 2, "D10": 1, "D20": 0, "D40": 2}
    assert [i["name"] for i in f["images"]] == ["img_001.jpg", "img_002.jpg", "img_003.jpg", "img_004.jpg"]
    assert [(s["first"], s["last"], s["n_detections"], s["potholes"]) for s in f["segments"]] == [
        ("img_001.jpg", "img_003.jpg", 4, 1), ("img_004.jpg", "img_004.jpg", 1, 1)]  # fmt: skip
    # nid-de-poule d'abord (img_002 : 3 détections, img_004 : 1), puis les autres
    assert f["priority"] == ["img_002.jpg", "img_004.jpg", "img_003.jpg"]


def test_no_segments_without_a_dated_sequence():
    # cas réel : photos sans lien entre elles, triées par nom ; le « tronçon 2 » n'était que l'image restante
    f = aggregate(RESULTS, conf=0.18, segment_size=3)
    assert f["order"] == "nom" and f["segments"] == [] and f["segment_size"] == 0
    assert aggregate(_dated(RESULTS), 0.18, segment_size=0)["segments"] == []


def test_aggregate_orders_by_capture_date_when_all_images_have_one():
    rs = [dict(r, taken_at=f"2026-12-01T10:00:0{9 - k}") for k, r in enumerate(RESULTS)]
    assert aggregate(rs, 0.18)["order"] == "date"
    assert [i["name"] for i in aggregate(rs, 0.18)["images"]][0] == "img_004.jpg"


def test_verify_accepts_cited_facts_and_rejects_inventions():
    f = aggregate(RESULTS, conf=0.18, segment_size=3)
    ok = (
        "Sur 4 images, 3 présentent une dégradation (75 %), dont 2 nids-de-poule (D40) ; seuil 0,18. "
        "Voir img_002.jpg (score 0,81) et le tronçon 1. Le modèle retrouve environ 50 % des dégâts (RDD2022)."
    )
    assert verify(ok, f) == []
    bad = "Sur 4 images, 7 fissures ; voir img_099.jpg et une réparation de 1200 euros."
    problems = verify(bad, f)
    assert "image inconnue : img_099.jpg" in problems
    assert {"nombre absent des faits : 7", "nombre absent des faits : 1200"} <= set(problems)
    assert 4.0 in allowed_numbers(f) and 0.18 in allowed_numbers(f)


def test_verify_accepts_west_longitudes_with_or_without_sign():
    # cas réel : photos au Royaume-Uni, longitude négative ; le minus n'était pas lu et le texte juste était refusé
    rs = [dict(RESULTS[0], lat=53.052783, lon=-2.302261)] + RESULTS[1:]
    f = aggregate(rs, conf=0.18)
    for text in ("img_003.jpg (GPS 53.052783, -2.302261)", "img_003.jpg : 53,05° N, 2,30° O"):
        assert verify(text, f) == [], text
    assert verify("img_003.jpg (GPS 53.052783, -2.402261)", f) == ["nombre absent des faits : 2.402261"]


def test_verify_checks_numbers_written_in_words():
    f = aggregate(RESULTS, conf=0.18)  # 4 images, 3 avec dégradation, 5 détections
    assert verify("Quatre images, dont trois abîmées, cinq détections ; une seule sans rien.", f) == []
    assert verify("Sept fissures et dix-sept nids-de-poule.", f) == [
        "nombre absent des faits : Sept (7)", "nombre absent des faits : dix-sept (17)"]  # fmt: skip
    assert verify("Une deuxième passe et un revêtement à refaire.", f) == []  # « deuxième », articles : non lus


def test_verify_rejects_internal_field_names():
    # cas réel : « segment_size à 0, liste « segments » vide » et « recall_us » recopiés dans la synthèse
    f = aggregate(RESULTS, conf=0.18)
    problems = verify("Le rappel (recall_us) vaut 0,501 ; segment_size à 0.", f)
    assert problems == [f"nom de champ technique : {k} (à dire en mots)" for k in ("recall_us", "segment_size")]
    assert verify("Voir img_002.jpg ; le rappel mesuré aux États-Unis vaut 0,501.", f) == []


def test_fallback_summary_passes_its_own_verification():
    f = aggregate(RESULTS, conf=0.18)
    assert verify(fallback_summary(f), f) == []


def _jpeg_with_exif(path, gps=None, date=None, size=(600, 600)):
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    exif = Image.Exif()
    if date:
        exif[0x0132] = date
    if gps:
        (lat, lat_ref), (lon, lon_ref) = gps
        g = exif.get_ifd(0x8825)
        g.update({1: lat_ref, 2: tuple(IFDRational(v) for v in lat), 3: lon_ref, 4: tuple(IFDRational(v) for v in lon)})
    Image.new("RGB", size, (120, 120, 120)).save(path, exif=exif)


def test_read_exif_gps_and_date(tmp_path):
    p = tmp_path / "a.jpg"
    _jpeg_with_exif(p, gps=(((45, 45, 36), "N"), ((4, 51, 0), "W")), date="2026:12:01 10:30:00")
    e = read_exif(p)
    assert e["taken_at"] == "2026-12-01T10:30:00"
    assert e["lat"] == pytest.approx(45.76) and e["lon"] == pytest.approx(-4.85)
    _jpeg_with_exif(tmp_path / "b.jpg")
    assert read_exif(tmp_path / "b.jpg") == {"taken_at": None, "lat": None, "lon": None}


# --------------------------------------------------------------------------- graphe


def _facts_from(messages):
    return json.loads(messages[1]["content"].split("Faits :\n", 1)[1])


def honest(messages):
    f = _facts_from(messages)
    first = f["priority"][0]
    return (f"### Synthèse\nSur {f['n_images']} images, {f['images_with_damage']} présentent au moins une "
            f"dégradation, pour {f['n_detections']} détections.\n### Zones à examiner en priorité\n- {first}\n"
            f"### Recommandations\n- Vérifier sur place ; le modèle ne retrouve qu'environ "
            f"{round(100 * f['limits']['recall_us'])} % des dégâts.")  # fmt: skip


class Liar:
    """Invente un nombre aux `lies` premiers appels, puis répond honnêtement."""

    def __init__(self, lies):
        self.lies, self.calls = lies, []

    def __call__(self, messages):
        self.calls.append(messages)
        text = honest(messages)
        return text + " Coût estimé : 4321 euros." if len(self.calls) <= self.lies else text


@pytest.fixture
def setup(tmp_path):
    pytest.importorskip("langgraph")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    from roadshift.serve.detector import Detector
    from tests.tiny_yolo import tiny_yolo_onnx

    imgs = tmp_path / "photos"
    imgs.mkdir()
    for k in range(5):
        _jpeg_with_exif(imgs / f"route_{k:03d}.jpg", gps=(((45, 45, 36 + k), "N"), ((4, 51, 0), "E")),
                        date=f"2026:12:01 10:00:0{k}")  # fmt: skip
    return Detector(tiny_yolo_onnx(tmp_path / "tiny.onnx")), sorted(str(p) for p in imgs.iterdir())


def test_graph_verified_on_first_draft(setup):
    from roadshift.agent.graph import build_graph

    det, images = setup
    s = build_graph(det, honest).invoke({"images": images})
    assert s["verified"] and s["attempts"] == 1 and s["problems"] == []
    assert s["facts"]["n_detections"] == 10 and s["facts"]["totals"]["D20"] == 5 and s["facts"]["gps"] == 5
    assert s["facts"]["order"] == "date"


def test_graph_retries_with_the_list_of_problems(setup):
    from roadshift.agent.graph import build_graph

    det, images = setup
    llm = Liar(lies=1)
    s = build_graph(det, llm).invoke({"images": images})
    assert s["verified"] and s["attempts"] == 2
    assert s["history"][0]["problems"] == ["nombre absent des faits : 4321"] and s["history"][1]["problems"] == []
    assert "4321" in llm.calls[1][-1]["content"]  # le second essai reçoit le problème à corriger
    assert "4321" not in s["summary"]


def test_graph_falls_back_after_max_retries(setup):
    from roadshift.agent.graph import build_graph

    det, images = setup
    s = build_graph(det, Liar(lies=99), max_retries=2).invoke({"images": images})
    assert not s["verified"] and s["attempts"] == 3
    assert s["summary"] == fallback_summary(s["facts"]) and verify(s["summary"], s["facts"]) == []


def test_report_files(setup, tmp_path):
    from roadshift.agent.graph import build_graph
    from roadshift.agent.report import render

    det, images = setup
    s = build_graph(det, honest).invoke({"images": images})
    md = render(s, tmp_path / "rapport", "faux-llm").read_text(encoding="utf-8")
    assert "**vérifiée**" in md and "| D20 | faïençage | 5 |" in md and "GPS 45.76" in md
    assert len(list((tmp_path / "rapport" / "annotees").glob("*.jpg"))) == len(s["facts"]["priority"])
    dump = json.loads((tmp_path / "rapport" / "rapport.json").read_text(encoding="utf-8"))
    assert dump["verified"] and len(dump["detections"]) == 5
    assert "## Tronçons" in md  # photos datées : séquence
    undated = dict(s, facts=aggregate([dict(r, taken_at=None) for r in s["results"]], 0.18))
    assert "## Tronçons" not in render(undated, tmp_path / "r3", "faux-llm").read_text(encoding="utf-8")
    failed = build_graph(det, Liar(lies=99)).invoke({"images": images})
    assert "synthèse automatique" in render(failed, tmp_path / "r2", "faux-llm").read_text(encoding="utf-8")


def test_litellm_client_without_network():
    pytest.importorskip("litellm")
    from roadshift.agent.graph import litellm_llm

    llm = litellm_llm("openai/gpt-4o-mini", mock_response="### Synthèse\nRien à signaler.")
    assert llm([{"role": "user", "content": "test"}]) == "### Synthèse\nRien à signaler."
