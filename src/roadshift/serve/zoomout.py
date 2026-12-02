"""Sonde « zoom arrière » : la même photo réduite au centre d'un fond gris, pour tester l'effet de l'échelle.

Hypothèse testée : un grand nid-de-poule au premier plan est manqué parce que RDD2022 montre surtout des dégâts petits
et lointains (caméra embarquée). Si le dégât est détecté une fois l'image réduite, l'échelle est en cause.

    python -m roadshift.serve.zoomout --images photos/a.jpg photos/b.jpg --scales 1 0.5 0.35 0.25 --out zoomout/

Les boîtes sont ramenées dans les coordonnées de la photo d'origine ; une image annotée par échelle, plus un CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from roadshift.serve.detector import DEFAULT_CONF

FILL = 114  # même gris que le letterbox d'Ultralytics


def zoom_out(img_rgb: np.ndarray, scale: float, fill: int = FILL) -> tuple[np.ndarray, tuple[int, int]]:
    """Image réduite d'un facteur scale, centrée sur un fond gris de la taille d'origine ; renvoie (toile, décalage)."""
    h, w = img_rgb.shape[:2]
    if scale >= 1:
        return img_rgb, (0, 0)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img_rgb, fill)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = small
    return canvas, (ox, oy)


def to_original(box: list[float], scale: float, offset: tuple[int, int], size: tuple[int, int]) -> list[float]:
    """Boîte [x1, y1, x2, y2] de la toile -> coordonnées de la photo d'origine (size = (w, h)), bornée à l'image."""
    if scale >= 1:
        return list(box)
    (ox, oy), (w, h) = offset, size
    x1, y1, x2, y2 = ((box[0] - ox) / scale, (box[1] - oy) / scale, (box[2] - ox) / scale, (box[3] - oy) / scale)
    return [float(np.clip(x1, 0, w)), float(np.clip(y1, 0, h)), float(np.clip(x2, 0, w)), float(np.clip(y2, 0, h))]


def probe(detector, img_rgb: np.ndarray, scales: list[float], conf: float = DEFAULT_CONF) -> list[dict]:
    """Détections pour chaque échelle, boîtes en coordonnées d'origine."""
    h, w = img_rgb.shape[:2]
    out = []
    for s in scales:
        canvas, offset = zoom_out(img_rgb, s)
        dets = detector.predict(canvas, conf=conf)["detections"]
        out.append({"scale": s, "detections": [dict(d, box=to_original(d["box"], s, offset, (w, h))) for d in dets]})
    return out


def main(argv: list[str] | None = None) -> None:
    from PIL import Image, ImageOps

    from roadshift.serve.demo import annotate
    from roadshift.serve.detector import Detector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, nargs="+", type=Path)
    ap.add_argument("--model", type=Path, default=Path("models/yolo11s_s1_fp32.onnx"))
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.5, 0.35, 0.25])
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--out", type=Path, default=Path("zoomout"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    det = Detector(a.model)
    rows = []
    for p in a.images:
        img = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        h, w = img.shape[:2]
        print(f"\n{p.name} ({w}×{h})")
        for r in probe(det, img, a.scales, a.conf):
            ds = sorted(r["detections"], key=lambda d: -d["score"])
            annotate(img, ds).save(a.out / f"{p.stem}_x{r['scale']:g}.jpg", quality=88)
            top = " ; ".join(f"{d['label']} {d['score']:.2f} [{d['box'][2] - d['box'][0]:.0f}×"
                             f"{d['box'][3] - d['box'][1]:.0f} px]" for d in ds[:6])  # fmt: skip
            print(f"  échelle {r['scale']:<5g} {len(ds):>2} détection(s)  {top}")
            rows += [{"image": p.name, "scale": r["scale"], "label": d["label"], "score": round(d["score"], 4),
                      **{k: round(v, 1) for k, v in zip(("x1", "y1", "x2", "y2"), d["box"], strict=True)}}
                     for d in ds]  # fmt: skip
    with open(a.out / "zoomout.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image", "scale", "label", "score", "x1", "y1", "x2", "y2"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n{a.out}/ : images annotées (boîtes en coordonnées d'origine) et zoomout.csv")


if __name__ == "__main__":
    main()
