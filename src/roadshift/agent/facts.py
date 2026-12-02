"""Faits d'un rapport d'inspection : tout ce que le texte a le droit de citer, calculé en Python.

Le modèle de langage ne reçoit que ces faits et ne fait que rédiger ; verify() contrôle ensuite que chaque nombre
et chaque nom d'image cités figurent bien ici.
"""

from __future__ import annotations

import contextlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from roadshift.serve.api import DESCRIPTIONS

CLASSES = list(DESCRIPTIONS)
# Limites mesurées dans le projet (README, fiche du modèle), rappelées dans chaque rapport.
LIMITS = {
    "conf": 0.18,
    "recall_us": 0.501,
    "precision_us": 0.493,
    "latency_ms_pc": 123,
}


def _ratio(v) -> float:
    num, den = (v.numerator, v.denominator) if hasattr(v, "numerator") else v
    return float(num) / float(den) if den else 0.0


def read_exif(path: Path) -> dict:
    """Date de prise de vue et position GPS (degrés décimaux) si l'image les contient ; sinon des None."""
    from PIL import Image

    out = {"taken_at": None, "lat": None, "lon": None}
    try:
        exif = Image.open(path).getexif()
    except Exception:
        return out
    stamp = exif.get(0x9003) or exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
    if stamp:
        with contextlib.suppress(ValueError):
            out["taken_at"] = datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S").isoformat()
    gps = exif.get_ifd(0x8825)
    if gps and 2 in gps and 4 in gps:

        def deg(dms, ref):
            v = _ratio(dms[0]) + _ratio(dms[1]) / 60 + _ratio(dms[2]) / 3600
            return -v if ref in ("S", "W") else v

        out["lat"] = round(deg(gps[2], gps.get(1, "N")), 6)
        out["lon"] = round(deg(gps[4], gps.get(3, "E")), 6)
    return out


def priority_key(img: dict) -> tuple:
    """Règle de priorité simple et explicite (pas une mesure de gravité) : présence d'un nid-de-poule, puis nombre
    de dégradations détectées, puis score maximal."""
    counts = img["counts"]
    return (-(counts.get("D40", 0) > 0), -img["n"], -img["max_score"], img["name"])


def aggregate(results: list[dict], conf: float, segment_size: int = 10, top: int = 5) -> dict:
    """results : [{"name", "detections" (sortie du détecteur), "taken_at", "lat", "lon"}].

    Images triées par date de prise de vue si toutes en ont une, sinon par nom. Tronçons de segment_size images
    consécutives seulement si toutes les photos sont datées (une vraie séquence) et segment_size > 0 : des photos
    sans date, triées par nom, ne forment pas un trajet et leurs « tronçons » ne voudraient rien dire."""
    order = "date" if results and all(r.get("taken_at") for r in results) else "nom"
    rs = sorted(results, key=(lambda r: r["taken_at"]) if order == "date" else (lambda r: r["name"]))
    images = []
    for r in rs:
        dets = r["detections"]
        counts = Counter(d["label"] for d in dets)
        images.append({"name": r["name"], "n": len(dets), "counts": {c: counts.get(c, 0) for c in CLASSES},
                       "max_score": round(max((d["score"] for d in dets), default=0.0), 2),
                       "lat": r.get("lat"), "lon": r.get("lon"), "taken_at": r.get("taken_at")})  # fmt: skip
    totals = {c: sum(i["counts"][c] for i in images) for c in CLASSES}
    n_img, with_damage = len(images), sum(i["n"] > 0 for i in images)
    segments = []
    step = segment_size if order == "date" and segment_size > 0 else 0
    for k in range(0, n_img, step) if step else ():
        seg = images[k : k + step]
        segments.append({"index": k // step + 1, "first": seg[0]["name"], "last": seg[-1]["name"],
                         "n_images": len(seg), "n_detections": sum(i["n"] for i in seg),
                         "images_with_damage": sum(i["n"] > 0 for i in seg),
                         "potholes": sum(i["counts"]["D40"] for i in seg)})  # fmt: skip
    return {
        "conf": conf,
        "n_images": n_img,
        "n_detections": sum(totals.values()),
        "images_with_damage": with_damage,
        "pct_images_with_damage": round(100 * with_damage / n_img) if n_img else 0,
        "totals": totals,
        "classes": DESCRIPTIONS,
        "order": order,
        "gps": sum(i["lat"] is not None for i in images),
        "segment_size": step,
        "segments": segments,
        "priority": [i["name"] for i in sorted([i for i in images if i["n"]], key=priority_key)[:top]],
        "images": images,
        "limits": LIMITS,
    }


# --------------------------------------------------------------------------- vérification du texte

NUM = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w])")
CODES = re.compile(r"\bD(?:00|10|20|40)\b|RDD2022|YOLO11s?|ONNX|FP32|INT8")

# Nombres écrits en lettres, de deux à vingt (« un » et « une » sont surtout des articles : non contrôlés).
_WORDS = ("deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize",
          "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf", "vingt")  # fmt: skip
WORDS = {w: v for v, w in enumerate(_WORDS, start=2)}
# Noms de champs (recall_us, segment_size…) : jargon interne, à dire en mots. Les noms d'images sont retirés avant.
FIELD = re.compile(r"(?<![\w.-])[a-z]+(?:_[a-z0-9]+)+(?![\w.-])")
WORD_NUM = re.compile(r"(?<![\w-])(" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")s?(?![\w-])", re.I)


def allowed_numbers(facts: dict) -> set[float]:
    """Valeurs absolues des nombres présents dans les faits (récursivement), plus leurs arrondis usuels.

    Comparaison sans le signe : le texte peut écrire une longitude -2,30 comme « 2,30° ouest »,
    et NUM ne lit pas le signe moins (« 1-10 » ne doit pas devenir -10).
    """
    vals: set[float] = set()

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, int | float):
            for v in (x, round(x, 2), round(x, 1), round(x), round(100 * x, 1), round(100 * x)):
                vals.add(round(abs(float(v)), 6))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)

    walk(facts)
    return vals


def verify(text: str, facts: dict) -> list[str]:
    """Problèmes du texte : nombres absents des faits, images inconnues. Liste vide = texte vérifié."""
    names = {i["name"] for i in facts["images"]}
    problems = []
    for cited in sorted(set(re.findall(r"[\w.-]+\.(?:jpe?g|png|webp)", text, flags=re.I))):
        if cited not in names:
            problems.append(f"image inconnue : {cited}")
    clean = text
    for n in sorted(names, key=len, reverse=True):
        clean = clean.replace(n, " ")
    clean = CODES.sub(" ", clean)
    allowed = allowed_numbers(facts)
    for m in NUM.finditer(clean):
        v = round(float(m.group(1).replace(",", ".")), 6)
        if v not in allowed:
            problems.append(f"nombre absent des faits : {m.group(1)}")
    for name in sorted(set(FIELD.findall(clean))):
        problems.append(f"nom de champ technique : {name} (à dire en mots)")
    for m in WORD_NUM.finditer(clean):
        v = WORDS[m.group(1).lower()]
        if v not in allowed:
            problems.append(f"nombre absent des faits : {m.group(1)} ({v})")
    return problems


def fallback_summary(facts: dict) -> str:
    """Synthèse déterministe, utilisée si le texte rédigé ne passe pas la vérification."""
    t, k = facts["totals"], facts["images_with_damage"]
    parts = " ; ".join(f"{c} {facts['classes'][c]} : {t[c]}" for c in CLASSES if t[c])
    verb = "présente" if k <= 1 else "présentent"
    lines = [f"Sur {facts['n_images']} images, {k} {verb} au moins une dégradation détectée "
             f"({facts['pct_images_with_damage']} %), pour {facts['n_detections']} détection(s) au total"
             + (f" ({parts})." if parts else ".")]  # fmt: skip
    if facts["priority"]:
        lines.append("À examiner en priorité : " + ", ".join(facts["priority"]) + ".")
    return "\n\n".join(lines)
