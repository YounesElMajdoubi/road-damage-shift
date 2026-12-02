"""Rapport d'inspection : Markdown + images annotées + JSON, à partir de l'état final du graphe.

    python -m roadshift.agent.report --images <dossier> --model models/yolo11s_s1_fp32.onnx \
        --llm deepseek/deepseek-chat --out rapport/

Les tableaux sont produits par le code (exacts par construction) ; seule la synthèse est rédigée par le modèle de
langage, et elle est vérifiée (roadshift.agent.facts.verify).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from roadshift.agent.facts import CLASSES, LIMITS

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def fr(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def render(state: dict, out: Path, llm_name: str) -> Path:
    from PIL import Image, ImageOps

    from roadshift.serve.demo import annotate

    f = state["facts"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "annotees").mkdir(exist_ok=True)
    by_name = {r["name"]: r for r in state["results"]}
    for name in f["priority"]:
        r = by_name[name]
        img = np.asarray(ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB"))
        annotate(img, r["detections"]).save(out / "annotees" / f"{Path(name).stem}.jpg", quality=88)

    status = ("Synthèse rédigée par un modèle de langage, **vérifiée** : chaque nombre et chaque image cités figurent "
              "dans les données ci-dessous.") if state["verified"] else (
              "La synthèse rédigée n'a pas passé la vérification après plusieurs essais : **synthèse automatique** "
              "ci-dessous, calculée directement à partir des données.")  # fmt: skip
    head = (f"Généré le {datetime.now():%d/%m/%Y %H:%M} ; {f['n_images']} images ; seuil de confiance "
            f"{fr(f['conf'])}. Modèle de détection : YOLO11s (ONNX) ; rédaction : {llm_name}.")  # fmt: skip
    L = ["# Rapport d'inspection de chaussée", "", head, "", f"> {status}", "", state["summary"], "",
         "## Détections par classe", "", "| Classe | Description | Détections |", "|---|---|---:|"]  # fmt: skip
    L += [f"| {c} | {f['classes'][c]} | {f['totals'][c]} |" for c in CLASSES]
    if f["segments"]:  # seulement pour une séquence de photos datées (voir facts.aggregate)
        L += ["", f"## Tronçons ({f['segment_size']} images consécutives, triées par date de prise de vue)", "",
              "| Tronçon | Images | Avec dégradation | Détections | Nids-de-poule |",
              "|---:|---|---:|---:|---:|"]  # fmt: skip
        L += [f"| {s['index']} | {s['first']} → {s['last']} | {s['images_with_damage']} / {s['n_images']} | "
              f"{s['n_detections']} | {s['potholes']} |" for s in f["segments"]]  # fmt: skip
    if f["priority"]:
        L += ["", "## Images à examiner en priorité", "",
              "Règle de tri : présence d'un nid-de-poule, puis nombre de détections, puis score maximal "
              "(règle simple, pas une mesure de gravité).", ""]  # fmt: skip
        for name in f["priority"]:
            i = next(x for x in f["images"] if x["name"] == name)
            where = f" ; GPS {i['lat']}, {i['lon']}" if i["lat"] is not None else ""
            det = ", ".join(f"{i['counts'][c]} {c}" for c in CLASSES if i["counts"][c])
            L += [f"### {name}", "", f"{det} ; score max {fr(i['max_score'])}{where}", "",
                  f"![{name}](annotees/{Path(name).stem}.jpg)", ""]  # fmt: skip
    L += ["## Limites", "",
          f"- Mesurées sur le test États-Unis au seuil {fr(LIMITS['conf'])} : le modèle retrouve environ "
          f"{round(100 * LIMITS['recall_us'])} % des dégradations annotées, et environ "
          f"{round(100 * LIMITS['precision_us'])} % de ses détections sont justes. Une route sans détection n'est donc "
          "pas une route saine.",
          "- Conçu pour des vues de la route en perspective, prises depuis un véhicule ; les gros plans sont mal "
          "reconnus.",
          "- Ce rapport oriente une inspection sur place ; il ne la remplace pas.", ""]  # fmt: skip
    md = out / "rapport.md"
    md.write_text("\n".join(L), encoding="utf-8")
    dump = {"facts": f, "verified": state["verified"], "attempts": state.get("attempts"),
            "verification_history": state.get("history"),
            "detections": [{k: r[k] for k in ("name", "detections", "size", "taken_at", "lat", "lon")}
                           for r in state["results"]]}  # fmt: skip
    (out / "rapport.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    from roadshift.agent.graph import build_graph, litellm_llm
    from roadshift.serve.detector import Detector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="dossier de photos")
    ap.add_argument("--model", type=Path, default=Path("models/yolo11s_s1_fp32.onnx"))
    ap.add_argument("--llm", required=True, help="modèle LiteLLM, ex. deepseek/deepseek-chat ou ollama/llama3.1")
    ap.add_argument("--conf", type=float, default=LIMITS["conf"])
    ap.add_argument(
        "--segment-size",
        type=int,
        default=10,
        help="images par tronçon ; 0 = pas de tronçons (jamais de tronçons si une photo n'est pas datée)",
    )
    ap.add_argument("--out", type=Path, default=Path("rapport"))
    a = ap.parse_args(argv)
    images = sorted(str(p) for p in a.images.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        raise SystemExit(f"aucune image dans {a.images}")
    graph = build_graph(Detector(a.model), litellm_llm(a.llm), a.conf, segment_size=a.segment_size)
    state = graph.invoke({"images": images})
    md = render(state, a.out, a.llm)
    print(f"{md} ({'synthèse vérifiée' if state['verified'] else 'synthèse automatique : vérification échouée'}, "
          f"{state['attempts']} rédaction(s))")  # fmt: skip


if __name__ == "__main__":
    main()
