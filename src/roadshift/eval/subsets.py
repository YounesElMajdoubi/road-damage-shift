"""Évaluer des sous-ensembles d'un jeu déjà prédit, sans refaire d'inférence.

Les tests par pays (test_Japan, ...) et leurs versions « au moins un dégât » (test_Japan_pos, ...) sont des
sous-ensembles de source_test : on filtre ses predictions.json sur chaque liste. Valable parce que la prédiction
d'une image ne dépend pas des autres images du lot (images carrées : pas de bordure qui dépende du lot).

    python -m roadshift.eval.subsets --run <run> --data <dataset> --from-tag source_test \
        --to-tags test_Japan test_Japan_pos test_India test_India_pos test_Czech test_Czech_pos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from roadshift.eval.metrics import read_image_list
from roadshift.eval.report import tag_to_list


def subset_predictions(run: Path, data: Path, from_tag: str, to_tags: list[str]) -> dict[str, int]:
    """Écrit run/eval_<tag>/predictions.json pour chaque tag ; renvoie le nombre de boîtes gardées."""
    src = set(read_image_list(data / tag_to_list(from_tag)))
    preds = json.loads((run / f"eval_{from_tag}" / "predictions.json").read_text())
    counts = {}
    for tag in to_tags:
        stems = set(read_image_list(data / tag_to_list(tag)))
        if not stems <= src:
            raise ValueError(f"{tag} n'est pas un sous-ensemble de {from_tag} ({len(stems - src)} images en plus)")
        kept = [p for p in preds if str(p["image_id"]) in stems]
        out = run / f"eval_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "predictions.json").write_text(json.dumps(kept))
        counts[tag] = len(kept)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--from-tag", default="source_test")
    ap.add_argument("--to-tags", nargs="+", required=True)
    a = ap.parse_args(argv)
    print(subset_predictions(a.run, a.data, a.from_tag, a.to_tags))


if __name__ == "__main__":
    main()
