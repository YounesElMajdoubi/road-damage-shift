"""Agent de rapport d'inspection (LangGraph) : photos d'une route -> rapport Markdown vérifié.

    detect -> aggregate -> write -> verify --(problèmes, essais restants)--> write
                                         \\--(vérifié ou essais épuisés)----> render

- detect : détecteur ONNX du projet (aucun modèle de langage) ;
- aggregate : comptages, tronçons, priorités, en Python (roadshift.agent.facts) ;
- write : un modèle de langage (LiteLLM) rédige la synthèse à partir des seuls faits ;
- verify : chaque nombre et chaque image cités doivent figurer dans les faits ; sinon, nouvelle rédaction avec la
  liste des problèmes, puis, après max_retries, synthèse déterministe (le rapport le signale).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from roadshift.agent.facts import aggregate, fallback_summary, read_exif, verify

LLM = Callable[[list[dict]], str]  # messages au format OpenAI -> texte

SYSTEM = """Tu rédiges la synthèse d'un rapport d'inspection de chaussée, en français, pour un service technique.
Règles impératives :
- N'utilise QUE les faits JSON fournis. N'invente aucun nombre, aucune image, aucune localisation.
- Tout nombre que tu écris doit apparaître tel quel dans les faits. Pas de calcul.
- Écris tous les nombres en chiffres (5, pas « cinq ») et les décimales avec une virgule (0,18, pas 0.18).
- Cite les images par leur nom exact de fichier.
- Vocabulaire : « dégradation » (pas « dommage ») et « tronçon » (pas « segment »).
- N'écris jamais le nom d'un champ des faits (ex. recall_us, segment_size, n_images) : dis-le en mots.
- Si la liste « segments » est vide, n'écris rien sur les tronçons, les séquences ou l'ordre des photos.
- Pas de listes numérotées (utilise des tirets).
- Le modèle de détection est imparfait : présente les détections comme des zones à vérifier sur place, pas comme
  des constats. Rappelle en une phrase que le modèle ne retrouve qu'environ 50 % des dégradations (rappel
  mesuré aux États-Unis), donc qu'une route sans détection n'est pas forcément saine.
Structure (titres de niveau 3) : ### Synthèse, ### Zones à examiner en priorité, ### Recommandations.
Longueur : 150 à 250 mots."""


class State(TypedDict, total=False):
    images: list[str]
    results: list[dict]
    facts: dict
    summary: str
    problems: list[str]
    attempts: int
    verified: bool
    history: list[dict]


def litellm_llm(model: str, temperature: float = 0.2, **kwargs) -> LLM:
    """Client LiteLLM (ex. "deepseek/deepseek-chat", "ollama/llama3.1") ; clés API lues dans l'environnement.
    kwargs : options passées à litellm.completion (ex. mock_response pour un test sans réseau)."""

    def call(messages: list[dict]) -> str:
        from litellm import completion

        resp = completion(model=model, messages=messages, temperature=temperature, **kwargs)
        return resp.choices[0].message.content

    return call


def build_graph(detector, llm: LLM, conf: float = 0.18, max_retries: int = 2, segment_size: int = 10):
    def detect(state: State) -> State:
        from PIL import Image, ImageOps

        results = []
        for p in map(Path, state["images"]):
            img = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
            out = detector.predict(img, conf=conf)
            results.append({"name": p.name, "path": str(p), "detections": out["detections"],
                            "size": out["image_size"], **read_exif(p)})  # fmt: skip
        return {"results": results}

    def aggregate_node(state: State) -> State:
        return {"facts": aggregate(state["results"], conf, segment_size), "attempts": 0, "history": []}

    def write(state: State) -> State:
        facts = {k: v for k, v in state["facts"].items() if k != "images"}  # le détail par image reste hors prompt
        facts["images_with_detections"] = [i for i in state["facts"]["images"] if i["n"]]
        payload = "Faits :\n" + json.dumps(facts, ensure_ascii=False, indent=1)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": payload}]
        if state.get("problems"):
            fix = "Ce texte contient des erreurs, corrige-les sans rien inventer :\n- " + "\n- ".join(state["problems"])
            messages += [{"role": "assistant", "content": state["summary"]}, {"role": "user", "content": fix}]
        return {"summary": llm(messages).strip(), "attempts": state.get("attempts", 0) + 1}

    def check(state: State) -> State:
        problems = verify(state["summary"], state["facts"])
        history = state.get("history", []) + [
            {"attempt": state["attempts"], "problems": problems, "text": state["summary"]}
        ]
        return {"problems": problems, "verified": not problems, "history": history}

    def route(state: State) -> str:
        if state["verified"]:
            return "done"
        return "retry" if state["attempts"] <= max_retries else "fallback"

    def fallback(state: State) -> State:
        return {"summary": fallback_summary(state["facts"]), "verified": False}

    g = StateGraph(State)
    for name, fn in (("detect", detect), ("aggregate", aggregate_node), ("write", write), ("verify", check),
                     ("fallback", fallback)):  # fmt: skip
        g.add_node(name, fn)
    g.add_edge(START, "detect")
    g.add_edge("detect", "aggregate")
    g.add_edge("aggregate", "write")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", route, {"retry": "write", "done": END, "fallback": "fallback"})
    g.add_edge("fallback", END)
    return g.compile()
