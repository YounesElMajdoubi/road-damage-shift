"""Analyse d'erreurs d'un détecteur au seuil du F1 : nature des fausses alertes et des dégâts manqués.

Catégories (configs/default.yaml, section errors, fixées avant tout résultat) :
- fausse alerte : doublon > classe > localisation > fond ;
- dégât manqué : classe > localisation > manqué.
L'appariement est celui des métriques (glouton par score, même classe, IoU >= 0,5), restreint aux prédictions
au-dessus du seuil.

    python -m roadshift.eval.errors --run <run> --data <dataset> --conf 0.18 --out-dir results/errors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from roadshift.eval.metrics import box_iou, load_ground_truth, load_predictions, load_sizes, read_image_list
from roadshift.eval.report import CLASSES, tag_to_list

FP_TYPES = ["doublon", "classe", "localisation", "fond"]
FN_TYPES = ["classe", "localisation", "manqué"]


def classify_image(gc, gb, pc, pb, ps, conf: float, iou_fg: float = 0.5, iou_bg: float = 0.1):
    """Une image -> (types des prédictions >= conf, types des dégâts, IoU max de chaque prédiction).

    Type d'une prédiction : "tp" ou un de FP_TYPES ; type d'un dégât : "détecté" ou un de FN_TYPES."""
    keep = ps >= conf
    pc, pb, ps = pc[keep], pb[keep], ps[keep]
    order = np.argsort(-ps, kind="stable")
    pc, pb, ps = pc[order], pb[order], ps[order]
    ious = box_iou(pb, gb) if len(pb) and len(gb) else np.zeros((len(pb), len(gb)))
    used = np.zeros(len(gb), dtype=bool)
    tp = np.zeros(len(pb), dtype=bool)
    for k in range(len(pb)):
        cand = np.where((gc == pc[k]) & ~used)[0]
        if len(cand):
            j = cand[np.argmax(ious[k, cand])]
            if ious[k, j] >= iou_fg:
                used[j] = tp[k] = True
    best = ious.max(1) if len(gb) else np.zeros(len(pb))
    p_type = []
    for k in range(len(pb)):
        same, other = gc == pc[k], gc != pc[k]
        if tp[k]:
            p_type.append("tp")
        elif (ious[k, same] >= iou_fg).any():
            p_type.append("doublon")
        elif (ious[k, other] >= iou_fg).any():
            p_type.append("classe")
        elif best[k] >= iou_bg:
            p_type.append("localisation")
        else:
            p_type.append("fond")
    g_type = []
    for j in range(len(gb)):
        col = ious[:, j] if len(pb) else np.zeros(0)
        if used[j]:
            g_type.append("détecté")
        elif ((col >= iou_fg) & (pc != gc[j])).any():
            g_type.append("classe")
        elif (col >= iou_bg).any():
            g_type.append("localisation")
        else:
            g_type.append("manqué")
    return (pc, pb, ps, p_type, best), g_type


def size_bin(area_pct: np.ndarray, edges: list[float]) -> np.ndarray:
    labels = np.array(["petite", "moyenne", "grande"])
    return labels[np.digitize(area_pct, edges)]


def tables(stems, gt, preds, sizes, conf, cfg):
    """DataFrames des prédictions (>= conf) et des dégâts, une ligne par boîte."""
    prow, grow = [], []
    for s in stems:
        gc, gb = gt[s]
        pc, pb, ps = preds.get(s, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)))
        (pc, pb, ps, ptype, best), gtype = classify_image(gc, gb, pc, pb, ps, conf, cfg["iou_match"],
                                                          cfg["iou_background"])  # fmt: skip
        w, h = sizes[s]
        for c, b, sc, t, io in zip(pc, pb, ps, ptype, best, strict=True):
            prow.append({"stem": s, "cls": CLASSES[c], "score": float(sc), "type": t, "max_iou": float(io),
                         "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})  # fmt: skip
        for c, b, t in zip(gc, gb, gtype, strict=True):
            area = 100 * (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
            grow.append({"stem": s, "cls": CLASSES[c], "type": t, "area_pct": float(area),
                         "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})  # fmt: skip
    box = ["x1", "y1", "x2", "y2"]
    p = pd.DataFrame(prow, columns=["stem", "cls", "score", "type", "max_iou", *box])
    g = pd.DataFrame(grow, columns=["stem", "cls", "type", "area_pct", *box])
    g["size"] = size_bin(g.area_pct.to_numpy(), cfg["size_bins_pct"]) if len(g) else []
    return p, g


def boot_share(df: pd.DataFrame, stems: list[str], mask: np.ndarray, n: int, seed: int) -> tuple[float, float, float]:
    """Part des lignes de df qui vérifient mask, avec IC 95 % par bootstrap des images."""
    idx = {s: i for i, s in enumerate(stems)}
    img = df.stem.map(idx).to_numpy()
    num = np.bincount(img[mask], minlength=len(stems)).astype(float)
    den = np.bincount(img, minlength=len(stems)).astype(float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(stems), np.full(len(stems), 1 / len(stems)), size=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (w @ num) / (w @ den)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def summarize(p: pd.DataFrame, g: pd.DataFrame, stems: list[str], tag: str, n: int, seed: int) -> pd.DataFrame:
    """Parts avec IC : types de fausses alertes, types de dégâts manqués, rappel par taille et par classe."""
    rows = []

    def add(kind, group, value, df, mask):
        share, lo, hi = boot_share(df, stems, mask, n, seed)
        rows.append({"eval": tag, "kind": kind, "group": group, "value": value, "n": int(len(df)),
                     "share": round(share, 4), "lo": round(lo, 4), "hi": round(hi, 4)})  # fmt: skip

    fp = p[p.type != "tp"]
    for t in FP_TYPES:
        add("fausses_alertes", "toutes", t, fp, (fp.type == t).to_numpy())
    fn = g[g.type != "détecté"]
    for t in FN_TYPES:
        add("dégâts_manqués", "tous", t, fn, (fn.type == t).to_numpy())
    add("rappel", "tous", "détecté", g, (g.type == "détecté").to_numpy())
    for col, groups in (("size", ["petite", "moyenne", "grande"]), ("cls", CLASSES)):
        for v in groups:
            sub = g[g[col] == v]
            if len(sub):
                add("rappel", col, v, sub, (sub.type == "détecté").to_numpy())
    add("précision", "toutes", "tp", p, (p.type == "tp").to_numpy())
    return pd.DataFrame(rows)


def gallery(p: pd.DataFrame, g: pd.DataFrame, per: int, seed: int) -> pd.DataFrame:
    """Exemples à dessiner, choisis par une règle fixe : fausses alertes « fond » de plus haut score, puis tirages
    au hasard (graine fixe) parmi les fausses alertes « localisation », les dégâts « manqués » et « classe »."""
    rng = np.random.default_rng(seed)
    fond = p[p.type == "fond"]
    picks = [("fausse_alerte_fond", fond.iloc[np.argsort(-fond.score.to_numpy(float), kind="stable")[:per]])]
    pools = [("fausse_alerte_localisation", p[p.type == "localisation"]), ("dégât_manqué", g[g.type == "manqué"]),
             ("dégât_mauvaise_classe", g[g.type == "classe"])]  # fmt: skip
    for name, df in pools:
        pick = np.sort(rng.choice(len(df), min(per, len(df)), replace=False)) if len(df) else []
        picks.append((name, df.iloc[pick]))
    rows = []
    for name, df in picks:
        for rank, (_, r) in enumerate(df.iterrows()):
            rows.append({"category": name, "rank": rank, "stem": r.stem, "cls": r.cls,
                         "score": r.get("score", np.nan), "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})  # fmt: skip
    return pd.DataFrame(rows)


def run(run_dir: Path, data: Path, conf: float, cfg: dict, out_dir: Path) -> pd.DataFrame:
    ecfg = cfg["errors"]
    sizes = load_sizes(data / "manifest.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for tag in ecfg["eval_sets"]:
        stems = read_image_list(data / tag_to_list(tag))
        gt = load_ground_truth(stems, data / "labels", sizes)
        preds = load_predictions(run_dir / f"eval_{tag}" / "predictions.json")
        p, g = tables(stems, gt, preds, sizes, conf, ecfg)
        p.round(2).to_csv(out_dir / f"errors_predictions_{tag}.csv", index=False)
        g.round(3).to_csv(out_dir / f"errors_gt_{tag}.csv", index=False)
        summaries.append(summarize(p, g, stems, tag, ecfg["n_boot"], cfg["project"]["seed"]))
        gallery(p, g, ecfg["gallery"]["per_category"], ecfg["gallery"]["seed"]).round(2).to_csv(
            out_dir / f"errors_gallery_{tag}.csv", index=False)  # fmt: skip
    s = pd.concat(summaries, ignore_index=True)
    s.to_csv(out_dir / "errors_summary.csv", index=False)
    (out_dir / "errors_info.json").write_text(json.dumps({"conf": conf, **ecfg}, indent=2, ensure_ascii=False))
    return s


def box_contrast(gray: np.ndarray, box) -> float:
    """Écart-type de la luminance (0-255) dans la boîte xyxy, bornée à l'image ; nan si la boîte est vide."""
    h, w = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = gray[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    return float(crop.std()) if crop.size else float("nan")


def add_contrast(g: pd.DataFrame, data: Path) -> pd.DataFrame:
    """Ajoute la colonne contrast à la table des dégâts (lit chaque image une fois)."""
    from PIL import Image

    g = g.copy()
    g["contrast"] = np.nan
    for stem, idx in g.groupby("stem").groups.items():
        path = next((data / "images" / stem.rsplit("_", 1)[0]).glob(f"{stem}.*"))
        gray = np.asarray(Image.open(path).convert("L"), dtype=float)
        g.loc[idx, "contrast"] = [box_contrast(gray, r[["x1", "y1", "x2", "y2"]]) for _, r in g.loc[idx].iterrows()]
    return g


def recall_by_contrast(gts: dict[str, pd.DataFrame], n: int, seed: int) -> pd.DataFrame:
    """Rappel par tercile de contraste ; terciles calculés sur tous les dégâts réunis (même découpe pour tous)."""
    allc = pd.concat(gts.values()).contrast.dropna()
    edges = np.quantile(allc, [1 / 3, 2 / 3])
    rows = []
    for tag, g in gts.items():
        g = g.dropna(subset=["contrast"])
        bins = np.array(["faible", "moyen", "fort"])[np.digitize(g.contrast, edges)]
        stems = sorted(g.stem.unique())
        for b in ("faible", "moyen", "fort"):
            sub = g[bins == b]
            share, lo, hi = boot_share(sub, stems, (sub.type == "détecté").to_numpy(), n, seed)
            rows.append({"eval": tag, "kind": "rappel", "group": "contrast", "value": b, "n": len(sub),
                         "share": round(share, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                         "edges": f"{edges[0]:.1f};{edges[1]:.1f}"})  # fmt: skip
    return pd.DataFrame(rows)


COLORS = {"gt": "#1baf7a", "pred": "#eb6834"}


def draw_gallery(sel: pd.DataFrame, preds: pd.DataFrame, gt: pd.DataFrame, data: Path, out_dir: Path, tag: str):
    """Une planche par catégorie : dégâts annotés en vert, prédictions (>= seuil) en orange, l'élément
    sélectionné en trait épais. Renvoie la liste des fichiers PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for cat, df in sel.groupby("category", sort=False):
        n = len(df)
        cols = min(4, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), df.iterrows(), strict=False):
            path = next((data / "images" / r.stem.rsplit("_", 1)[0]).glob(f"{r.stem}.*"))
            ax.imshow(Image.open(path).convert("RGB"))
            for kind, boxes in (("gt", gt[gt.stem == r.stem]), ("pred", preds[preds.stem == r.stem])):
                for _, b in boxes.iterrows():
                    focus = np.allclose([b.x1, b.y1, b.x2, b.y2], [r.x1, r.y1, r.x2, r.y2], atol=0.5)
                    ax.add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False,
                                               ec=COLORS[kind], lw=3.2 if focus else 1.0))  # fmt: skip
            score = "" if pd.isna(r.score) else f" {r.score:.2f}"
            ax.set_title(f"{r.stem}  {r.cls}{score}", fontsize=8)
        fig.suptitle(f"{tag} : {cat.replace('_', ' ')} (vert = annoté, orange = prédit, épais = exemple)",
                     fontsize=10)  # fmt: skip
        fig.tight_layout()
        slug = cat.replace("é", "e").replace("â", "a")  # noms ASCII : les accents s'abîment dans les zips Windows
        f = out_dir / f"gallery_{tag}_{slug}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(f)
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="dossier contenant eval_<tag>/predictions.json")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--conf", required=True, type=float, help="seuil du F1 choisi sur source_val")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/errors"))
    a = ap.parse_args(argv)
    print(run(a.run, a.data, a.conf, yaml.safe_load(a.config.read_text()), a.out_dir).to_string(index=False))


if __name__ == "__main__":
    main()
