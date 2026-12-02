"""Jeu de Kent (Dib, Sirlantzis, Howells, Data in Brief 2023 ; CC BY 4.0) : 713 photos de nids-de-poule secs ou
remplis d'eau, prises au téléphone au Royaume-Uni, une seule classe « pothole » -> D40.

Ajoute un pays « Kent » à un jeu déjà converti (même format que roadshift.data.convert : images/Kent, labels/Kent,
lignes dans manifest.csv, listes), pour que roadshift.eval.report / compare l'évaluent sans changement :

    python -m roadshift.data.kent --raw data/raw/kent --out <dataset converti> [--overwrite]

L'archive contient chaque fichier en double (dossier racine et Potholes.zip extrait) : les doublons sont fusionnés
après vérification qu'ils sont identiques octet pour octet. Les annotations YOLO fournies (TXT) sont comparées à la
conversion des XML, pour contrôle. Découpage par blocs de numéros consécutifs (photos d'une même rue / d'un même trou
probablement voisines), fixé dans configs/default.yaml avant tout résultat.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from roadshift.data.convert import MANIFEST_COLS, convert_one, load_config
from roadshift.data.splits import natural_key, shuffled_blocks, split_blocks
from roadshift.data.voc import parse_voc, voc_box_to_yolo

PATTERN = re.compile(r"^Pothole-(\d+)$")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
TOL_PX = 1.5  # écart toléré entre XML et TXT (le TXT de Kent décale les centres d'un pixel)


def kent_stem(name: str, country: str = "Kent") -> str:
    """Pothole-001 -> Kent_001 (le préfixe avant le dernier « _ » donne le pays, comme pour RDD2022)."""
    m = PATTERN.match(Path(name).stem)
    if not m:
        raise ValueError(f"nom inattendu : {name!r}")
    return f"{country}_{m.group(1)}"


def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unique_files(raw: Path, exts: set[str]) -> dict[str, Path]:
    """nom de base -> fichier ; les copies multiples doivent être identiques (sinon erreur)."""
    found: dict[str, list[Path]] = {}
    for p in sorted(raw.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts and PATTERN.match(p.stem):
            found.setdefault(p.stem, []).append(p)
    out = {}
    for stem, paths in found.items():
        if len({_digest(p) for p in paths}) > 1:
            raise ValueError(f"copies différentes de {stem} : {[str(p) for p in paths]}")
        out[stem] = paths[0]
    return out


def yolo_max_diff_px(converted: list[str], provided: Path, width: int, height: int) -> float | None:
    """Plus grand écart, en pixels, entre les boîtes converties des XML et celles du TXT fourni (classe ignorée :
    0 chez Kent, 3 = D40 ici). None si le nombre de boîtes diffère. Le TXT de Kent décale les centres d'un pixel
    (arrondi de son script de conversion) : on le mesure au lieu de l'exiger nul."""
    scale = np.array([width, height, width, height], dtype=float)
    a = np.array([[float(v) for v in ln.split()[1:]] for ln in converted]).reshape(-1, 4) * scale
    rows = [ln.split() for ln in provided.read_text().splitlines() if ln.strip()]
    b = np.array([[float(v) for v in r[1:]] for r in rows]).reshape(-1, 4) * scale
    if a.shape != b.shape:
        return None
    if not len(a):
        return 0.0
    a, b = a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
    return float(np.abs(a - b).max())


# Transformations du TXT (coordonnées normalisées cx, cy, w, h) testées quand il ne correspond pas au XML.
TRANSFORMS = {
    "identique": lambda b: b,
    "miroir_gauche_droite": lambda b: np.stack([1 - b[:, 0], b[:, 1], b[:, 2], b[:, 3]], 1),
    "miroir_haut_bas": lambda b: np.stack([b[:, 0], 1 - b[:, 1], b[:, 2], b[:, 3]], 1),
    "rotation_180": lambda b: np.stack([1 - b[:, 0], 1 - b[:, 1], b[:, 2], b[:, 3]], 1),
    "x_y_inverses": lambda b: np.stack([b[:, 1], b[:, 0], b[:, 3], b[:, 2]], 1),
    "quart_de_tour_a": lambda b: np.stack([1 - b[:, 1], b[:, 0], b[:, 3], b[:, 2]], 1),
    "quart_de_tour_b": lambda b: np.stack([b[:, 1], 1 - b[:, 0], b[:, 3], b[:, 2]], 1),
}


def read_yolo(path: Path) -> np.ndarray:
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    return np.array([[float(v) for v in r[1:5]] for r in rows]).reshape(-1, 4)


def best_transform(xml_norm: np.ndarray, txt_norm: np.ndarray, width: int, height: int) -> tuple[str, float | None]:
    """Transformation du TXT qui le rapproche le plus des boîtes du XML (normalisées par la taille réelle), et
    l'écart restant en pixels. ("", None) si le nombre de boîtes diffère."""
    if xml_norm.shape != txt_norm.shape or not len(xml_norm):
        return "", None
    scale = np.array([width, height, width, height], dtype=float)
    a = xml_norm * scale
    a = a[np.lexsort(a.T[::-1])]
    best = ("", float("inf"))
    for name, f in TRANSFORMS.items():
        b = f(txt_norm) * scale
        b = b[np.lexsort(b.T[::-1])]
        d = float(np.abs(a - b).max())
        if d < best[1]:
            best = (name, d)
    return best[0], round(best[1], 1)


def draw_compare(img: Path, xml: Path, txt: Path | None, dst: Path) -> None:
    """Photo avec les boîtes du XML (vert, trait épais) et du TXT (orange, trait fin)."""
    from PIL import Image, ImageDraw

    ann = parse_voc(xml)
    with Image.open(img) as im:
        im = im.convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        for o in ann.objects:
            d.rectangle([o.xmin, o.ymin, o.xmax, o.ymax], outline=(27, 175, 122), width=5)
        if txt is not None:
            for cx, cy, bw, bh in read_yolo(txt):
                d.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                            outline=(235, 104, 52), width=2)  # fmt: skip
        d.text((6, 6), f"{img.stem}  vert = XML  orange = TXT", fill=(255, 255, 255))
        im.save(dst, quality=90)


def make_split(stems: list[str], block_size: int, seed: int, spec: dict) -> dict[str, list[str]]:
    return split_blocks(shuffled_blocks(stems, block_size, seed), spec)


def remove_country(out: Path, country: str) -> None:
    """Retire un pays déjà ajouté (dossiers, lignes du manifeste) : pour --overwrite."""
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub / country, ignore_errors=True)
    man = out / "manifest.csv"
    if man.exists():
        with open(man, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        kept = [rows[0]] + [r for r in rows[1:] if r[0] != country]
        with open(man, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(kept)


def check_image(name: str, xml: Path, img: Path, txt: Path | None, r, diff_xml: float | None) -> dict:
    """Diagnostic d'une image : taille du XML contre taille réelle du fichier, orientation EXIF, nombre de boîtes,
    et écart au TXT fourni selon la taille utilisée pour normaliser (celle du XML ou celle du fichier)."""
    from PIL import Image

    ann = parse_voc(xml)
    with Image.open(img) as im:
        iw, ih = im.size
        orientation = int(im.getexif().get(0x0112, 1))
    n_txt = diff_img = None
    if txt is not None:
        n_txt = sum(1 for ln in txt.read_text().splitlines() if ln.strip())
        lines = ["0 " + " ".join(f"{v:.6f}" for v in voc_box_to_yolo(o.xmin, o.ymin, o.xmax, o.ymax, iw, ih))
                 for o in ann.objects]  # fmt: skip
        diff_img = yolo_max_diff_px(lines, txt, iw, ih)
        xml_norm = np.array([voc_box_to_yolo(o.xmin, o.ymin, o.xmax, o.ymax, iw, ih) for o in ann.objects]).reshape(
            -1, 4
        )
        transform, diff_t = best_transform(xml_norm, read_yolo(txt), iw, ih)
    else:
        transform, diff_t = "", None
    return {"name": name, "stem": r.stem, "split": r.split, "xml_w": ann.width, "xml_h": ann.height, "img_w": iw,
            "img_h": ih, "exif_orientation": orientation, "n_xml": len(ann.objects), "n_kept": r.n_boxes,
            "n_dropped": sum(r.stats.dropped.values()), "n_txt": n_txt,
            "diff_px_xml_size": None if diff_xml is None else round(diff_xml, 1),
            "diff_px_img_size": None if diff_img is None else round(diff_img, 1),
            "best_txt_transform": transform, "diff_px_after_transform": diff_t}  # fmt: skip


def run(raw: Path, out: Path, cfg: dict, overwrite: bool = False, draw: int = 0) -> dict:
    kc, data_cfg = cfg["kent"], cfg["data"]
    country = kc["country"]
    if (out / "images" / country).exists():
        if not overwrite:
            raise FileExistsError(f"{out}/images/{country} existe déjà (utiliser --overwrite)")
        remove_country(out, country)
    xmls, imgs = unique_files(raw, {".xml"}), unique_files(raw, IMG_EXTS)
    txts = unique_files(raw, {".txt"})
    if set(xmls) != set(imgs):
        raise ValueError(f"XML sans image : {sorted(set(xmls) - set(imgs))[:5]} ; image sans XML : "
                         f"{sorted(set(imgs) - set(xmls))[:5]}")  # fmt: skip
    names = sorted(xmls, key=natural_key)
    stems = {n: kent_stem(n, country) for n in names}
    split = make_split(list(stems.values()), kc["block_size"], cfg["project"]["seed"], kc["split"])
    split_of = {s: k for k, ss in split.items() for s in ss}

    data_cfg = dict(data_cfg, label_aliases={**(data_cfg.get("label_aliases") or {}), **kc["label_aliases"]})
    for sub in ("images", "labels"):
        (out / sub / country).mkdir(parents=True, exist_ok=True)
    results, diffs = [], {}
    checks = []
    for n in names:
        r = convert_one(country, stems[n], split_of[stems[n]], xmls[n], imgs[n], out, data_cfg)
        results.append(r)
        lines = (out / "labels" / country / f"{stems[n]}.txt").read_text().splitlines()
        if n in txts:
            diffs[n] = yolo_max_diff_px(lines, txts[n], r.width, r.height)
        checks.append(check_image(n, xmls[n], imgs[n], txts.get(n), r, diffs.get(n)))
    disagree = sorted((n for n, d in diffs.items() if d is None or d > TOL_PX), key=natural_key)
    finite = [d for d in diffs.values() if d is not None]

    man = out / "manifest.csv"
    new = not man.exists()
    classes = data_cfg["classes"]
    with open(man, "a", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        if new:
            wr.writerow(MANIFEST_COLS + [f"n_{c}" for c in classes])
        for r in results:
            wr.writerow([r.country, r.stem, r.split, r.dst.relative_to(out).as_posix(),
                         f"labels/{r.country}/{r.stem}.txt", r.width, r.height, r.out_width, r.out_height,
                         int(r.resized), r.n_boxes] + [r.per_class.get(c, 0) for c in classes])  # fmt: skip
    by_split: dict[str, list] = {k: [] for k in split}
    for r in results:
        by_split[r.split].append(r)
    for k, rs in by_split.items():
        rels = sorted((f"./{r.dst.relative_to(out).as_posix()}" for r in rs), key=natural_key)
        (out / f"list_{k}.txt").write_text("\n".join(rels) + "\n", encoding="utf-8", newline="\n")

    kept, dropped, unknown = Counter(), Counter(), Counter()
    for r in results:
        kept.update(r.stats.kept)
        dropped.update(r.stats.dropped)
        unknown.update(r.stats.unknown_labels)
    areas = [100 * float(ln.split()[3]) * float(ln.split()[4]) for r in results
             for ln in (out / "labels" / country / f"{r.stem}.txt").read_text().splitlines()]  # fmt: skip
    sizes = np.array([(r.width, r.height) for r in results])
    with open(out / f"check_{country}.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(checks[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(checks)
    size_mismatch = [c for c in checks if (c["xml_w"], c["xml_h"]) != (c["img_w"], c["img_h"])]
    stats = {
        "country": country,
        "xml_size_differs_from_image": len(size_mismatch),
        "xml_size_is_image_size_swapped": sum(
            (c["xml_w"], c["xml_h"]) == (c["img_h"], c["img_w"]) for c in size_mismatch
        ),
        "exif_orientation_counts": dict(Counter(c["exif_orientation"] for c in checks)),
        # images en désaccord (écart > TOL_PX) : transformation du TXT qui les explique (écart restant <= TOL_PX)
        "txt_disagreement_explained_by": dict(
            Counter(
                c["best_txt_transform"]
                if c["diff_px_after_transform"] is not None and c["diff_px_after_transform"] <= TOL_PX
                else "inexpliqué"
                for c in checks
                if c["name"] in disagree
            )
        ),  # fmt: skip
        "n_images": len(results),
        "boxes_kept": dict(kept),
        "boxes_dropped": dict(dropped),
        "unknown_labels": dict(unknown),
        "images_without_box": sum(r.n_boxes == 0 for r in results),
        "split_images": {k: len(v) for k, v in by_split.items()},
        "split_boxes": {k: sum(r.n_boxes for r in v) for k, v in by_split.items()},
        "yolo_txt_checked": len(diffs),
        "yolo_txt_max_diff_px": round(max(finite), 2) if finite else None,
        "yolo_txt_box_count_mismatch": sum(d is None for d in diffs.values()),
        "yolo_txt_disagree": disagree,  # nombre de boîtes différent, ou écart > TOL_PX
        "width_min_med_max": [int(sizes[:, 0].min()), int(np.median(sizes[:, 0])), int(sizes[:, 0].max())],
        "height_min_med_max": [int(sizes[:, 1].min()), int(np.median(sizes[:, 1])), int(sizes[:, 1].max())],
        "box_area_pct_q25_med_q75": [round(float(np.percentile(areas, q)), 2) for q in (25, 50, 75)],
        "resized": sum(r.resized for r in results),
    }
    (out / f"stats_{country}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    if draw:  # pires désaccords d'abord, pour contrôle visuel

        def gap(c):
            return c["diff_px_img_size"] if c["diff_px_img_size"] is not None else -1.0

        worst = sorted((c for c in checks if c["name"] in disagree), key=gap, reverse=True)
        (out / f"check_{country}").mkdir(exist_ok=True)
        for c in worst[:draw]:
            n = c["name"]
            draw_compare(imgs[n], xmls[n], txts.get(n), out / f"check_{country}" / f"{n}.jpg")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/kent"))
    ap.add_argument("--out", type=Path, required=True, help="jeu converti auquel ajouter le pays Kent")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--draw", type=int, default=0, help="dessine les N pires désaccords XML / TXT (contrôle visuel)")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.raw, a.out, load_config(a.config), a.overwrite, a.draw), indent=1))


if __name__ == "__main__":
    main()
