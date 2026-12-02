import numpy as np
import pandas as pd
import pytest

from roadshift.eval.errors import boot_share, classify_image, gallery, size_bin, summarize, tables
from roadshift.eval.metrics import compute, match

CFG = {"iou_match": 0.5, "iou_background": 0.1, "size_bins_pct": [0.5, 2.0]}


def _arr(boxes):
    return np.array(boxes, dtype=float).reshape(-1, 4)


def test_each_error_category_on_a_hand_built_image():
    gc = np.array([0, 0, 1, 2, 3])
    gb = _arr([[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210], [300, 300, 310, 310],
               [400, 400, 410, 410]])  # fmt: skip
    pc = np.array([0, 0, 3, 1, 0, 2, 1])
    pb = _arr([[0, 0, 10, 10],  # tp (dégât 0)
               [0, 0, 10, 11],  # doublon du dégât 0
               [100, 100, 110, 110],  # classe : D40 sur un D00 -> dégât 1 « classe »
               [200, 200, 216, 216],  # localisation : IoU 0,39 avec le dégât 2 (même classe)
               [500, 500, 510, 510],  # fond
               [300, 300, 310, 310],  # tp (dégât 3), mais sous le seuil -> ignoré
               [0, 0, 1, 1]])  # fmt: skip
    ps = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.05])
    (pc2, _, _, ptype, _), gtype = classify_image(gc, gb, pc, pb, ps, conf=0.2)
    assert ptype == ["tp", "doublon", "classe", "localisation", "fond"]
    assert gtype == ["détecté", "classe", "localisation", "manqué", "manqué"]


def test_no_predictions_or_no_damage():
    (_, _, _, ptype, _), gtype = classify_image(np.array([1]), _arr([[0, 0, 5, 5]]), np.zeros(0, int), _arr([]),
                                                np.zeros(0), conf=0.1)  # fmt: skip
    assert ptype == [] and gtype == ["manqué"]
    (_, _, _, ptype, _), gtype = classify_image(np.zeros(0, int), _arr([]), np.array([2]), _arr([[0, 0, 5, 5]]),
                                                np.array([0.9]), conf=0.1)  # fmt: skip
    assert ptype == ["fond"] and gtype == []


def _random_scene(seed=0, n_img=40):
    rng = np.random.default_rng(seed)
    stems, gt, preds, sizes = [], {}, {}, {}
    for i in range(n_img):
        s = f"X_{i:03d}"
        stems.append(s)
        sizes[s] = (100, 100)
        n = rng.integers(0, 4)
        xy = rng.uniform(0, 80, (n, 2))
        wh = rng.uniform(3, 20, (n, 2))
        gb = np.hstack([xy, xy + wh])
        gc = rng.integers(0, 4, n)
        gt[s] = (gc, gb)
        m = rng.integers(0, 5)
        pb = np.vstack([gb + rng.normal(0, 2, gb.shape), rng.uniform(0, 80, (m, 2)).repeat(2, 1) + [0, 0, 8, 8]])
        pc = np.concatenate([np.where(rng.random(n) < 0.8, gc, (gc + 1) % 4), rng.integers(0, 4, m)])
        preds[s] = (pc, pb, rng.random(n + m))
    return stems, gt, preds, sizes


@pytest.mark.parametrize("conf", [0.1, 0.4, 0.7])
def test_recall_and_precision_agree_with_the_metrics_module(conf):
    stems, gt, preds, sizes = _random_scene()
    p, g = tables(stems, gt, preds, sizes, conf, CFG)
    ref = compute(match(stems, gt, preds, 4), conf)
    assert (g.type == "détecté").mean() == pytest.approx(ref["recall"])
    assert (p.type == "tp").mean() == pytest.approx(ref["precision"])


def test_summary_shares_sum_to_one_and_ci_brackets_point():
    stems, gt, preds, sizes = _random_scene(1, 60)
    p, g = tables(stems, gt, preds, sizes, 0.3, CFG)
    s = summarize(p, g, stems, "t", n=200, seed=0)
    for kind in ("fausses_alertes", "dégâts_manqués"):
        assert s[s.kind == kind].share.sum() == pytest.approx(1.0, abs=1e-3)
    assert ((s.lo <= s.share + 1e-9) & (s.share <= s.hi + 1e-9)).all()


def test_boot_share_and_size_bins():
    df = pd.DataFrame({"stem": ["a", "a", "b", "c"]})
    share, lo, hi = boot_share(df, ["a", "b", "c"], np.array([True, False, True, True]), n=500, seed=0)
    assert share == 0.75 and 0 <= lo <= share <= hi <= 1
    assert size_bin(np.array([0.1, 0.5, 1.9, 2.0, 7.0]), [0.5, 2.0]).tolist() == [
        "petite", "moyenne", "moyenne", "grande", "grande"]  # fmt: skip


def test_gallery_is_deterministic_and_takes_top_background_scores():
    stems, gt, preds, sizes = _random_scene(2, 80)
    p, g = tables(stems, gt, preds, sizes, 0.2, CFG)
    a, b = gallery(p, g, per=3, seed=42), gallery(p, g, per=3, seed=42)
    pd.testing.assert_frame_equal(a, b)
    top = a[a.category == "fausse_alerte_fond"].score.tolist()
    assert top == sorted(p[p.type == "fond"].score, reverse=True)[:3]


def test_box_contrast():
    from roadshift.eval.errors import box_contrast

    g = np.zeros((20, 20))
    g[:, 10:] = 100
    assert box_contrast(g, [0, 0, 10, 10]) == 0.0
    assert box_contrast(g, [5, 0, 15, 20]) == pytest.approx(50.0)
    assert box_contrast(g, [-5, -5, 30, 30]) == pytest.approx(50.0)  # bornée à l'image
    assert np.isnan(box_contrast(g, [25, 25, 30, 30]))


def test_contrast_recall_and_gallery_drawing(tmp_path):
    from PIL import Image

    from roadshift.eval.errors import add_contrast, draw_gallery, recall_by_contrast

    data = tmp_path / "data"
    (data / "images" / "X").mkdir(parents=True)
    rng = np.random.default_rng(0)
    stems, gt, preds, sizes = _random_scene(3, 12)
    for s in stems:
        Image.fromarray(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)).save(data / "images" / "X" / f"{s}.jpg")
    p, g = tables(stems, gt, preds, sizes, 0.2, CFG)
    g = add_contrast(g, data)
    assert g.contrast.notna().all() and (g.contrast > 0).all()
    r = recall_by_contrast({"a": g, "b": g}, n=50, seed=0)
    assert len(r) == 6 and r.n.sum() == 2 * len(g)
    files = draw_gallery(gallery(p, g, per=2, seed=0), p, g, data, tmp_path / "png", "a")
    assert files and all(f.stat().st_size > 1000 for f in files)


def test_no_prediction_above_threshold_still_summarizes():
    stems, gt, preds, sizes = _random_scene(4, 10)
    p, g = tables(stems, gt, preds, sizes, 2.0, CFG)  # seuil > 1 : aucune prédiction gardée
    assert len(p) == 0 and list(p.columns)[:4] == ["stem", "cls", "score", "type"]
    s = summarize(p, g, stems, "t", n=20, seed=0)
    assert s[(s.kind == "rappel") & (s.group == "tous")].share.item() == 0.0
    assert s[s.kind == "dégâts_manqués"].set_index("value").share["manqué"] == 1.0
    assert len(gallery(p, g, per=2, seed=0))
