"""Q4a : analyser chaque photo à plusieurs échelles (image réduite au centre d'un fond gris), puis fusionner.

Une seule passe d'inférence par image et par échelle donne les deux méthodes comparées :
- « single » = l'échelle 1 seule (le détecteur déployé tel quel) ;
- « multi » = toutes les échelles, boîtes ramenées aux coordonnées d'origine, NMS par classe.

    # prédictions au format Ultralytics, lisibles par roadshift.eval.report / compare
    python -m roadshift.serve.multiscale predict --model models/yolo11s_s1_fp32.onnx --data <jeu converti> \\
        --tags source_val source_test test_United_States test_Kent --out runs_q4a

    # latence : une échelle contre plusieurs, sur des photos quelconques
    python -m roadshift.serve.multiscale bench --model models/yolo11s_s1_fp32.onnx --images photos --limit 100
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from roadshift.eval.metrics import nms
from roadshift.serve.zoomout import to_original, zoom_out

SCALES = (1.0, 0.5, 0.25)


def predict_scales(detector, img_rgb: np.ndarray, scales=SCALES, conf: float = 0.001, iou: float = 0.7,
                   max_det: int = 300) -> tuple[dict[float, list[dict]], dict[float, float]]:  # fmt: skip
    """Détections par échelle (boîtes en coordonnées d'origine) et temps par échelle en ms (réduction comprise)."""
    h, w = img_rgb.shape[:2]
    dets, ms = {}, {}
    for s in scales:
        t0 = time.perf_counter()
        canvas, offset = zoom_out(img_rgb, s)
        out = detector.predict(canvas, conf=conf, iou=iou, max_det=max_det)["detections"]
        dets[s] = [dict(d, box=to_original(d["box"], s, offset, (w, h))) for d in out]
        ms[s] = (time.perf_counter() - t0) * 1000
    return dets, ms


def fuse(per_scale: list[list[dict]], iou: float = 0.7, max_det: int = 300) -> list[dict]:
    """Toutes les échelles ensemble, NMS par classe (comme le détecteur), triées par score, max_det au plus."""
    ds = [d for lst in per_scale for d in lst]
    if not ds:
        return []
    boxes = np.array([d["box"] for d in ds], dtype=float)
    scores = np.array([d["score"] for d in ds], dtype=float)
    cls = np.array([d["class_id"] for d in ds], dtype=float)
    offset = cls[:, None] * (boxes.max() + 1.0)  # boîtes de classes différentes jamais comparées
    keep = nms(boxes + offset, scores, iou)[:max_det]
    return [ds[i] for i in keep]


def to_ultralytics(stem: str, dets: list[dict]) -> list[dict]:
    """Format predictions.json d'Ultralytics : bbox xywh (coin haut-gauche), category_id = classe + 1."""
    return [{"image_id": stem, "category_id": d["class_id"] + 1, "score": d["score"],
             "bbox": [round(d["box"][0], 2), round(d["box"][1], 2), round(d["box"][2] - d["box"][0], 2),
                      round(d["box"][3] - d["box"][1], 2)]} for d in dets]  # fmt: skip


def read_rgb(path: Path) -> np.ndarray:
    """Comme le chargeur d'Ultralytics (cv2.imread, BGR -> RGB)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def predict_dataset(detector, data: Path, tags: list[str], out: Path, scales=SCALES, conf: float = 0.001,
                    iou: float = 0.7, max_det: int = 300, only_classes: dict[str, list[int]] | None = None,
                    limit: int | None = None) -> Path:  # fmt: skip
    """Écrit out/single et out/multi (eval_<tag>/predictions.json) et out/timings.csv.

    only_classes : {tag: [classes gardées]} (ex. test_Kent -> [3] : seule la classe D40 y est annotée)."""
    from roadshift.eval.report import tag_to_list

    if scales[0] != 1.0:
        raise ValueError("la première échelle doit être 1 (méthode de référence « single »)")
    only_classes = only_classes or {}
    timings = []
    for tag in tags:
        rels = [ln.strip() for ln in (data / tag_to_list(tag)).read_text().splitlines() if ln.strip()]
        rels = rels[:limit] if limit else rels
        single, multi = [], []
        for rel in rels:
            stem = Path(rel).stem
            per, ms = predict_scales(detector, read_rgb(data / rel), scales, conf, iou, max_det)
            t0 = time.perf_counter()
            fused = fuse(list(per.values()), iou, max_det)
            ms_fuse = (time.perf_counter() - t0) * 1000
            keep = only_classes.get(tag)
            if keep is not None:
                per[1.0] = [d for d in per[1.0] if d["class_id"] in keep]
                fused = [d for d in fused if d["class_id"] in keep]
            single += to_ultralytics(stem, per[1.0])
            multi += to_ultralytics(stem, fused)
            timings.append({"tag": tag, "stem": stem, **{f"ms_x{s:g}": round(v, 1) for s, v in ms.items()},
                            "ms_fuse": round(ms_fuse, 2)})  # fmt: skip
        for method, preds in (("single", single), ("multi", multi)):
            d = out / method / f"eval_{tag}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "predictions.json").write_text(json.dumps(preds))
        print(f"{tag} : {len(rels)} images", flush=True)
    with open(out / "timings.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(timings[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(timings)
    return out


def latency_summary(timings_csv: Path, scales=SCALES) -> dict:
    """Médianes par image (ms) : échelle 1 seule, et somme des échelles + fusion."""
    with open(timings_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    single = np.array([float(r["ms_x1"]) for r in rows])
    multi = np.array([sum(float(r[f"ms_x{s:g}"]) for s in scales) + float(r["ms_fuse"]) for r in rows])
    return {"n_images": len(rows), "single_ms_median": round(float(np.median(single)), 1),
            "multi_ms_median": round(float(np.median(multi)), 1),
            "ratio_median": round(float(np.median(multi / single)), 2)}  # fmt: skip


def decide(rows: list[dict], kent: str = "test_Kent", guards=("source_test", "test_United_States")) -> dict:
    """Règle de décision de Q4a (fixée avant les résultats) sur les lignes de compare (a = multi, b = single)."""
    by = {(r["eval"], r["metric"]): r for r in rows if r["comparison"] == "model_paired"}
    gain = by[(kent, "recall")]
    ok_gain = gain["lo"] > 0
    drops = {f"{t}/{m}": by[(t, m)]["hi"] < 0 for t in guards for m in ("mAP50", "precision")}
    return {
        "recall_gain_significant": ok_gain,
        "significant_drops": [k for k, v in drops.items() if v],
        "adopt": bool(ok_gain and not any(drops.values())),
    }


def bench(detector, images: list[Path], scales=SCALES, out: Path | None = None) -> dict:
    """Latence sur des photos quelconques (aucune annotation nécessaire)."""
    import tempfile

    rows = []
    for p in images:
        per, ms = predict_scales(detector, read_rgb(p), scales, conf=0.18)
        t0 = time.perf_counter()
        fuse(list(per.values()))
        rows.append({"stem": p.stem, **{f"ms_x{s:g}": round(v, 1) for s, v in ms.items()},
                     "ms_fuse": round((time.perf_counter() - t0) * 1000, 2)})  # fmt: skip
    path = out or Path(tempfile.mkdtemp()) / "bench.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return latency_summary(path, scales)


EVAL_NAMES = {"source_test": "Test source", "test_United_States": "Test États-Unis", "test_Kent": "Test Kent"}
METRIC_NAMES = {"recall": "rappel", "precision": "précision", "F1": "F1", "mAP50": "mAP50"}


def plot_comparisons(cmp_csv: Path, out_png: Path) -> Path:
    """Écarts appariés multi - single avec IC 95 %, une ligne par (jeu, métrique), un seul axe (points de
    proportion). Point plein = IC qui exclut 0."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(cmp_csv, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["comparison"] == "model_paired"]
    evals = [e for e in EVAL_NAMES if any(r["eval"] == e for r in rows)]
    ink, grid = "#1f2a44", "#9aa0a6"
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * (len(rows) + len(evals)) + 0.9))
    y, ticks, labels = 0, [], []
    for e in evals:
        for m in METRIC_NAMES:
            r = next((r for r in rows if r["eval"] == e and r["metric"] == m), None)
            if r is None:
                continue
            d, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=ink, lw=2, solid_capstyle="round")
            ax.plot(d, y, "o", ms=8, color=ink, mfc=ink if sig else "white", mew=2)
            x_label = max(hi, 0.0)  # jamais sur la ligne du zéro
            ax.annotate(f"{d:+.3f}", (x_label, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=ink)  # fmt: skip
            ticks.append(y)
            labels.append(f"{EVAL_NAMES[e]} : {METRIC_NAMES[m]}")
            y -= 1
        y -= 0.6
    ax.axvline(0, color=grid, lw=1)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("écart multi-échelle - échelle 1 (IC 95 %, bootstrap apparié)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Q4a : plusieurs échelles contre une seule (point plein = écart significatif)", fontsize=10,
                 loc="left")  # fmt: skip
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> None:
    import platform

    from roadshift.serve.detector import Detector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--d40-only", nargs="*", default=["test_Kent"], help="jeux où seule la classe D40 est annotée")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--limit", type=int)
    g = sub.add_parser("plot")
    g.add_argument("--comparisons", type=Path, default=Path("results/q4a_comparisons.csv"))
    g.add_argument("--out", type=Path, default=Path("results/q4a_diffs.png"))
    b = sub.add_parser("bench")
    b.add_argument("--images", required=True, type=Path)
    b.add_argument("--limit", type=int, default=100)
    b.add_argument("--out", type=Path)
    for q in (p, b):
        q.add_argument("--model", type=Path, default=Path("models/yolo11s_s1_fp32.onnx"))
        q.add_argument("--scales", nargs="+", type=float, default=list(SCALES))
        q.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "plot":
        print(plot_comparisons(a.comparisons, a.out))
        return
    det = Detector(a.model, a.threads)
    if a.cmd == "predict":
        predict_dataset(det, a.data, a.tags, a.out, a.scales, a.conf,
                        only_classes={t: [3] for t in a.d40_only}, limit=a.limit)  # fmt: skip
        print(json.dumps(latency_summary(a.out / "timings.csv", a.scales)))
    else:
        files = sorted(f for f in a.images.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})[: a.limit]
        res = bench(det, files, a.scales, a.out)
        print(json.dumps({**res, "threads": a.threads, "cpu": platform.processor() or platform.machine()}))


if __name__ == "__main__":
    main()
