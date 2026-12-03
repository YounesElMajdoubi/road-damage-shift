# Fiche du modèle : road-damage-shift YOLO11s (ONNX FP32)

Fiche rédigée selon la structure de Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019). Tous les chiffres viennent de runs tracés dans MLflow ; les sources sont indiquées entre crochets et détaillées dans le [README](README.md).

## En bref

Détecteur de dégradations de chaussée sur des photos prises depuis un véhicule. Quatre classes : **D00** fissure longitudinale, **D10** fissure transversale, **D20** faïençage, **D40** nid-de-poule. Entraîné sur trois pays (Japon, Inde, Tchéquie), évalué aussi sur un pays jamais vu (États-Unis). Version déployée : ONNX FP32, exécutée sur CPU sans PyTorch ; démo en ligne, dans le navigateur : https://huggingface.co/spaces/YounesElMajdoubi/road-damage-shift.

| | Test source (Japon + Inde + Tchéquie) | États-Unis (jamais vu) |
|---|---:|---:|
| mAP@50 | 0,363 [0,341 ; 0,393] | 0,391 [0,347 ; 0,446] |
| F1 au seuil 0,18 | 0,423 [0,399 ; 0,446] | 0,475 [0,457 ; 0,491] |

*Version déployée (ONNX FP32), IC 95 % par bootstrap des images [`results/deploy_scores.csv`].*

## Détails du modèle

- **Architecture** : YOLO11s (Ultralytics), 9,4 M de paramètres, 21,7 GFLOPs.
- **Entraînement** : Ultralytics 8.4.216, 50 epochs, images 640 × 640, batch 8, optimiseur AdamW (lr 0,00125, choisi par Ultralytics), graine 42, sans arrêt anticipé ; 82 min sur un GPU T4 (Kaggle). Poids initiaux pré-entraînés sur COCO (`yolo11s.pt`).
- **Export** : ONNX opset 17, entrée statique 1 × 3 × 640 × 640, sortie [1, 8, 8400].
- **Fichier** : `yolo11s_s1_fp32.onnx`, 37,9 Mo, SHA-256 `9af5f920781a3700cb8bc3a75fd1594fa34dbd7d0f0ec5e63301c6f4cf605eb3`.
- **Inférence** : `roadshift.serve.detector` (onnxruntime, numpy, OpenCV) ; prétraitement et post-traitement identiques à Ultralytics (1 052 boîtes sur 1 052 identiques sur le vrai modèle).
- **Seuil de décision** : 0,18, qui maximise le F1 sur la validation source ; NMS par classe à IoU 0,7 ; 300 boîtes au plus par image.
- **Licence** : AGPL-3.0 (héritée d'Ultralytics), qui couvre aussi les poids : exposer le modèle à des tiers par une API oblige à leur donner accès au code source.
- **Version des données** : empreinte SHA-256 du manifeste `aff1da5af0e1c61885e4a59ddc058d8f659638117f99ab5d1f5df525cc57e2da`.

## Usage prévu

- **Prévu** : repérer automatiquement des zones de chaussée à faire vérifier par une personne, sur des photos ou vidéos prises depuis un véhicule (vue de la route en perspective, comme une caméra embarquée ou Google Street View) ; démonstration et recherche sur la robustesse d'un détecteur.
- **Non prévu** :
  - décider seul d'une intervention ou d'une priorité de travaux, sans vérification humaine ;
  - photos en gros plan ou vues de dessus : le modèle n'a appris que des dégâts petits dans l'image (aire médiane 1 à 3 % de l'image) ;
  - mesurer la gravité, la surface ou la profondeur d'un dégât : le modèle ne fait que localiser et classer ;
  - pays, revêtements ou conditions très éloignés de ceux évalués ci-dessous sans nouvelle évaluation.

## Données

- **Entraînement** : RDD2022 (Arya et al., 2024, CC BY 4.0), Japon, Inde et Tchéquie : 6 180 images, 6 122 boîtes (D00 1 865, D10 1 088, D20 1 810, D40 1 359), dont 49 % d'images sans aucun dégât.
- **Découpage** : par blocs de 20 images consécutives, pour limiter les quasi-doublons entre entraînement et test (les métadonnées de trajet ne sont pas publiées : la fuite est réduite, pas exclue). Validation : 1 349 images ; test source : 1 300 images.
- **Pays jamais vu** : États-Unis, 1 005 images de test, 2 333 boîtes. Aucune image sans dégât dans ce sous-ensemble de RDD2022 : les fausses alertes sur route saine n'y sont pas mesurables.

## Évaluation

- **Métriques** : mAP@50 au sens COCO ; F1 micro « CRDDC » (IoU ≥ 0,5, classe correcte) au seuil choisi sur la validation source. IC 95 % par bootstrap des images (1 000 tirages) ; comparaisons appariées sur les mêmes images.
- **Contrôle** : le module d'évaluation reproduit les mAP@50 d'Ultralytics à 0,0012 près.

### Par classe (version déployée, États-Unis) [`results/deploy_scores.csv`]

| Classe | AP@50 |
|---|---:|
| D00 fissure longitudinale | 0,530 |
| D10 fissure transversale | 0,351 |
| D20 faïençage | 0,469 |
| D40 nid-de-poule (23 boîtes seulement) | 0,213 |

### Par pays (PyTorch FP32, même modèle avant export) [`results/ci_yolo11s.csv`]

| Test | mAP@50 | F1 |
|---|---:|---:|
| Japon | 0,390 [0,355 ; 0,437] | 0,442 [0,413 ; 0,474] |
| Inde | 0,396 [0,253 ; 0,552] | 0,402 [0,353 ; 0,451] |
| Tchéquie | 0,312 [0,250 ; 0,390] | 0,424 [0,353 ; 0,486] |
| États-Unis (jamais vu) | 0,412 [0,368 ; 0,468] | 0,497 [0,479 ; 0,513] |

La version déployée (ONNX) perd 0,005 (non significatif) sur le test source et 0,021 [0,011 ; 0,032] aux États-Unis par rapport à PyTorch ; cet écart mêle l'export et une différence d'entrée lors de l'évaluation (bordure 672 × 672 côté PyTorch) [`results/deploy_comparisons.csv`].

## Robustesse mesurée

- **Changement de pays** : pas de chute aux États-Unis (mAP@50 +0,044 [−0,012 ; +0,108], non significatif ; F1 +0,069 [+0,040 ; +0,098]) [`results/comparisons_s1.csv`].
- **Graine d'entraînement** : avec 3 graines, le mAP@50 États-Unis varie de 0,383 à 0,412, et deux graines diffèrent significativement : un écart d'environ 0,03 entre deux modèles entraînés une seule fois peut venir de la graine seule. Le modèle déployé (graine 42) est le meilleur des trois sur les États-Unis [`results/comparisons_s1_seeds.csv`].
- **Flou de bougé** : très sensible. Dès 9 px de flou (avec bruit et réenregistrement JPEG), le mAP@50 passe de 0,368 à 0,119 sur le test source et de 0,412 à 0,066 aux États-Unis. Le défloutage de Wiener (noyau connu) ou l'augmentation par flou à l'entraînement aident, sans retrouver le niveau net [`results/blur_scores.csv`].
- **CPU** : 204 ms par image (médiane, CPU Kaggle Xeon 2,20 GHz, 4 threads, modèle seul). La quantification INT8 testée (4 variantes) fait perdre environ −0,14 de mAP@50 aux États-Unis pour 10 % de vitesse : elle n'est pas retenue [`results/deploy_latency_kaggle.csv`, `results/q3b_scores.csv`]. Sur un PC personnel (processeur AMD, 4 threads) : 123 ms par image en médiane (p90 155 ms) [`results/deploy_latency_pc.csv`].
- **Adaptation à un nouveau pays** : fine-tuner sur environ 500 images annotées du pays, **avec rejeu** d'autant d'images sources ; sans rejeu, le modèle oublie les pays d'origine (−0,09 à −0,14 de mAP@50) [`results/replay_vs_target_only.csv`].
- **Gros plans de nids-de-poule (jeu de Kent, hors distribution)** : rappel 0,226 et AP@50 0,198 sur 213 photos (358 nids-de-poule). L'analyse à trois échelles monte le rappel à 0,433 (+0,207 [+0,164 ; +0,249]) mais coûte −0,085 et −0,096 de précision sur le test source et aux États-Unis, et × 3 en latence : elle n'est pas activée [`results/q4a_scores.csv`, `results/q4a_comparisons.csv`].
- **Référence sans entraînement** : Grounding DINO et Florence-2, utilisés zero-shot, sont loin derrière (Grounding DINO : 0,071 de mAP@50 par classe aux États-Unis) [`results/zeroshot_scores.csv`].

## Erreurs connues [`results/errors/`]

Au seuil 0,18, aux États-Unis : précision 0,493, rappel 0,501.

- Deux dégâts manqués sur trois ne sont touchés par aucune prédiction ; les confusions de classe sont rares (6 %).
- Près de la moitié des fausses alertes sont des erreurs de localisation : la zone abîmée est trouvée, mais la boîte recouvre mal l'annotation (souvent une grande boîte là où l'annotation en découpe plusieurs, ou l'inverse).
- Les fissures transversales (D10) sont les moins bien détectées (rappel 0,28 aux États-Unis, 0,20 sur le test source).
- Des éléments de chaussée peuvent déclencher de fausses alertes : plaques d'égout prises pour des nids-de-poule, ombres, rapiéçages (observation qualitative sur la galerie).
- **Gros plans de nids-de-poule** : sur 213 photos du jeu de Kent (téléphone, souvent vues plongeantes ; 358 nids-de-poule), le rappel n'est que de 0,226 (précision 0,286, AP@50 0,198, au seuil 0,18). Analyser chaque photo à trois échelles le porte à 0,433, mais fait chuter la précision sur les vues de RDD2022 (−0,085 et −0,096) : non retenu (README, Q4a). Les trous remplis d'eau restent manqués, même en réduisant l'image (observation sur des photos du Royaume-Uni).

## Limites

- Évalué sur quatre pays seulement, avec un seul pays jamais vu ; la conclusion « pas de chute aux États-Unis » ne se généralise pas à d'autres pays sans mesure.
- Fausses alertes sur route saine non mesurables aux États-Unis (aucune image sans dégât).
- Petits effectifs pour certaines classes et certains pays (23 nids-de-poule dans le test États-Unis, 2 fissures transversales dans le test Inde) : les AP par classe correspondants sont très incertains.
- Annotations RDD2022 parfois hétérogènes (découpage des longues fissures), ce qui pèse sur le mAP@50 et la localisation.
- Une seule configuration d'entraînement et d'export retenue ; d'autres tailles de modèle ou résolutions n'ont pas été testées.

## Considérations éthiques et risques

- **Faux négatifs** : un dégât manqué peut rester sans réparation. Le modèle en manque environ la moitié au seuil 0,18 : il doit servir à **orienter** une inspection humaine, pas à la remplacer.
- **Faux positifs** : ils coûtent du temps de vérification. Le seuil peut être ajusté selon le coût relatif des deux erreurs (paramètre `conf` de l'API).
- **Vie privée** : les photos de rue peuvent montrer des personnes et des plaques d'immatriculation. Le service ne stocke pas les images reçues ; un déploiement réel devrait flouter visages et plaques et définir une durée de conservation.
- **Équité entre territoires** : les performances varient selon les pays et les classes ; utiliser le modèle pour répartir des moyens d'entretien sans mesure locale pourrait désavantager des zones où il détecte moins bien.

## Citation des données

Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*.
