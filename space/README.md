---
title: Road Damage Shift
emoji: 🛣️
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: Dégradations de chaussée, YOLO11s ONNX dans le navigateur
---

# road-damage-shift : démo

Détection de dégradations de chaussée (fissures longitudinales et transversales, faïençage, nids-de-poule) sur une photo de route. YOLO11s entraîné sur RDD2022 (Japon, Inde, Tchéquie), exporté en ONNX et exécuté **dans le navigateur** avec onnxruntime-web : la photo n'est envoyée à aucun serveur.

Code, protocole, résultats et limites : https://github.com/YounesElMajdoubi/road-damage-shift (voir aussi la fiche du modèle, `MODEL_CARD.md`).

Fonctionne au mieux sur une vue de la route en perspective, prise depuis un véhicule ; les gros plans sont mal reconnus.
