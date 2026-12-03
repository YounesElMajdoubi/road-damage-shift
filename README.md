# road-damage-shift

**Démo en ligne : [huggingface.co/spaces/YounesElMajdoubi/road-damage-shift](https://huggingface.co/spaces/YounesElMajdoubi/road-damage-shift)** (le modèle tourne dans le navigateur, aucune installation).

Détection de dégradations de chaussée (fissures longitudinales D00, transversales D10, faïençage D20, nids-de-poule D40) qui reste fiable **dans un pays jamais vu**, **sous le flou de bougé** et **sur CPU**.

> Statut : projet terminé (semaines 1 à 4 et Q4a) ; bonus en cours.

## En bref

| Question | Résultat |
|---|---|
| Quel modèle tient le mieux dans un pays jamais vu ? | YOLO11s : +0,07 à +0,10 de mAP@50 sur RT-DETR-l aux États-Unis (3 seeds, IC 95 %), avec 3,5 fois moins de paramètres |
| Combien d'images annotées pour s'adapter ? | Gain significatif à partir de 500 images ; le rejeu d'images sources réduit fortement l'oubli des pays d'origine |
| Flou de bougé : Wiener ou augmentation ? | Les deux aident à tous les niveaux de flou, aucun ne rattrape les images nettes ; le meilleur dépend du jeu |
| CPU : INT8 ou FP32 ? | L'INT8 perd 0,145 de mAP@50 aux États-Unis pour 10 % de vitesse gagnée : ONNX FP32 retenu (123 ms par image sur PC) |
| Et sans entraînement (Grounding DINO, Florence-2) ? | Loin derrière : YOLO11s garde +0,34 de mAP@50 aux États-Unis |
| Plusieurs échelles pour les gros plans de nids-de-poule ? | Rappel presque doublé sur Kent, mais précision en baisse sur RDD2022 : non adopté, selon la règle fixée à l'avance |

Livrables : API FastAPI sans PyTorch, démo dans le navigateur, agent LangGraph de rapport d'inspection qui vérifie chaque chiffre, [fiche du modèle](MODEL_CARD.md).

## Questions de recherche

| # | Question | Coût réel associé |
|---|----------|-------------------|
| Q1 | Combien d'images annotées du pays cible faut-il pour récupérer la performance ? (0 / 50 / 200 / 500) | Coût **estimé** (modèle publié, non mesuré) : 3,3–12,1 h pour 500 images |
| Q2 | Le flou de bougé : défloutage Wiener avant détection ou augmentation par flou à l'entraînement ? | Wiener : 365 ms/image (médiane, CPU), en plus de la détection |
| Q3 | Quelle perte de précision pour quel gain de latence en ONNX / INT8 sur CPU ? | Latence CPU (Kaggle, 4 threads) : 204 ms/image en ONNX FP32, 183 ms en INT8 ; PC personnel (AMD, 4 threads) : 123 ms en ONNX FP32 |
| Q4a | Les gros nids-de-poule au premier plan sont-ils mieux détectés en analysant chaque photo à plusieurs échelles, sans réentraîner ? | Latence × 3,0 (une passe par échelle, médianes, pré- et post-traitement compris) : 196,5 → 592,3 ms/image sur PC, 162,8 → 491,4 ms sur Kaggle |

## Protocole

- **Données** : RDD2022, train annoté uniquement (le test officiel n'a pas d'annotations publiques).
- **Sources** : Japon + Inde + Tchéquie (70 / 15 / 15 %). **Cibles** : États-Unis (principale), Norvège (si disponible) — 1000 images de test figées + une réserve pour le few-shot.
- **Découpage par blocs** d'images consécutives pour limiter la fuite entre images voisines d'un même trajet.
- **Sélection de modèle** sur la validation source uniquement ; les jeux de test ne servent qu'à la mesure finale.
- **Même budget pour les deux modèles** (données, 50 epochs, batch 8, imgsz 640, seed), mais chacun avec le taux d'apprentissage de sa recette d'origine : YOLO11 en `optimizer: auto` d'Ultralytics (AdamW 0,00125), RT-DETR en AdamW 1e-4 (Zhao et al., CVPR 2024). Avec la recette YOLO, l'entraînement de RT-DETR a divergé (NaN persistant).
- Seeds fixées, empreinte sha256 du manifest de données enregistrée dans chaque run MLflow.

### Protocole Q1 (fixé avant les résultats few-shot)

- Fine-tuning du modèle S1 sur k = 50 / 200 / 500 images américaines (3 tirages imbriqués chacun) et sur toute la réserve (plafond) ; k = 0 = modèle S1 seul.
- 30 epochs pour tous les k, lr = lr S1 / 10 (AdamW), une mise à jour des poids par batch (`nbs` = batch = 8 ; avec l'accumulation par défaut d'Ultralytics, k = 50 n'aurait reçu qu'≈ 36 mises à jour, défaut repéré dans les logs du test de fonctionnement et corrigé avant tout résultat few-shot), seed d'entraînement fixe : la variance mesurée vient du choix des images.
- Aucune image cible en dehors des k annotées n'est utilisée : pas de validation cible, on évalue `last.pt`. Seuil du F1 choisi sur la validation source.
- Mesures avec IC bootstrap : test États-Unis figé (adaptation) et test source (oubli).
- **S2b, rejeu** (fixé après les résultats de S2, avant tout résultat avec rejeu) : mêmes runs, mêmes tirages et même recette, avec en plus autant d'images tirées du **train** source que d'images cibles (ratio 1:1, tirage seedé ; jamais d'image de validation ou de test source). Chaque run S2b est comparé à son jumeau S2 (même k, même tirage) sur les mêmes images de test. Le coût d'annotation est inchangé : les images sources sont déjà annotées.
- **Coût d'annotation estimé, pas mesuré** : 7,8 s par image + 7 à 34,5 s par boîte (Su et al. 2012 ; Papadopoulos et al., ICCV 2017), appliqués aux nombres exacts d'images et de boîtes de chaque sous-ensemble. Ces temps viennent d'objets ImageNet bien délimités ; une fissure fine ou un faïençage est probablement plus long à annoter, la borne haute est donc la plus réaliste.

### Protocole Q2 : flou de bougé (fixé avant les résultats)

- Modèle : YOLO11s S1 (seed 42). Jeux : test source et test États-Unis, floutés à 5 niveaux (0 = images d'origine, puis 9, 15, 21, 31 px).
- Flou de bougé linéaire, angle tiré une fois par image (0°, 45° ou 90°) et identique à tous les niveaux, puis bruit gaussien σ = 1 % ; réenregistrement JPEG (qualité 95). Le niveau « net » est l'image d'origine, sans bruit ni réenregistrement.
- (a) aucun traitement ; (b) défloutage de Wiener avant détection, K = 0,01, **avec le noyau exact** (borne optimiste : en réel il faudrait estimer le flou) ; (c) même recette d'entraînement que S1, avec en plus un `MotionBlur` aléatoire (p = 0,5, 3 à 31 px, angle quelconque) ajouté aux augmentations par défaut d'Ultralytics. Le générateur de flou de (c) diffère de celui du test, mais les intensités sont du même ordre.
- Mêmes images pour toutes les approches : écarts appariés (b − a) et (c − a) à chaque niveau, IC 95 % bootstrap. (c − a) sur images nettes mesure ce que coûte l'augmentation quand il n'y a pas de flou. Le temps de Wiener par image (CPU) est mesuré.

### Protocole Q3 : déploiement sans GPU (fixé avant les résultats)

- Modèle : YOLO11s S1 (seed 42), entrée fixe 640 × 640. Trois versions : PyTorch FP32, ONNX FP32 (opset 17), ONNX INT8.
- INT8 : quantification statique onnxruntime au format QDQ des **convolutions uniquement**, poids INT8 par canal, activations UINT8, calibration MinMax sur 200 images tirées du **train** source. *Correction après le run* : cette ligne affirmait que la tête de détection restait en FP32 ; c'est faux. L'inspection du modèle INT8 montre que les 88 convolutions sont quantifiées, dont les 25 de la tête et la convolution DFL qui décode les boîtes. Restent en FP32 : activations SiLU, concaténations, décodage final.
- Latence du modèle seul : même tenseur pour toutes les versions, batch 1, 20 passes d'échauffement puis 200 passes chronométrées ; médiane et 90e centile. Latence de bout en bout (pré/post-traitement compris) relevée pendant l'évaluation.
- Précision : IC bootstrap et écarts appariés. **Coût de la quantification = INT8 − ONNX FP32** (même prétraitement) ; l'écart PyTorch → ONNX est rapporté à part, car Ultralytics n'évalue pas PyTorch sur la même entrée : en mode rectangulaire (marge 0,5), une image carrée redimensionnée à 640 px est entourée d'une bordure jusqu'à 672 × 672, alors que l'ONNX statique reçoit 640 × 640.
- Même outil de latence (`roadshift.deploy.bench`) sur le CPU de Kaggle et sur un PC personnel.

### Protocole Q3b : peut-on sauver l'INT8 ? (exploratoire)

Décidé **après** les résultats de Q3 (perte INT8 de −0,145 aux États-Unis) et **avant** tout résultat Q3b ; présenté comme exploratoire pour cette raison.

- Plan 2 × 2 : quantifier la tête de détection ou la laisser en FP32 (`/model.23/`, 25 convolutions dont DFL ; les 63 autres restent quantifiées) × calibrer sur 200 images du train source ou sur 100 sources + 100 images américaines **non annotées**, tirées de la réserve few-shot (jamais du test ; aucun label lu).
- Le reste est identique à Q3. La variante « tête quantifiée, calibration source » reproduit Q3 et sert de contrôle.
- Référence : ONNX FP32 (même entrée 640 × 640), écarts appariés avec IC 95 % ; latence et taille de chaque variante.

### Protocole S4 : référence zero-shot (fixé avant les résultats)

- Deux détecteurs à vocabulaire ouvert, **sans aucun entraînement** sur RDD2022 : Grounding DINO base (`IDEA-Research/grounding-dino-base`) et Florence-2 large (`florence-community/Florence-2-large`, tâche `<OPEN_VOCABULARY_DETECTION>`). Révision exacte des poids enregistrée dans MLflow.
- Une phrase anglaise par classe, fixée avant tout résultat et jamais ajustée sur un test : `longitudinal crack` (D00), `transverse crack` (D10), `alligator crack` (D20), `pothole` (D40).
- Grounding DINO : score d'une classe = moyenne des probabilités des tokens de sa phrase (méthode d'évaluation COCO du modèle) ; une classe par boîte (la meilleure), 300 boîtes au plus par image (= `max_det` d'Ultralytics), score ≥ 0,01.
- Florence-2 ne donne pas de score par boîte : chaque boîte reçoit le score de la séquence générée (une génération par image et par classe, recherche en faisceau à 3). Le classement entre boîtes d'une même génération est donc arbitraire, ce qui pénalise son mAP ; son F1 est la lecture la plus juste.
- Mêmes images que YOLO11s (S1, seed 42, réévalué dans le même notebook : contrôle), même seuil du F1 choisi sur la validation source de chaque modèle, écarts appariés avec IC 95 %.
- Deux lectures : **par classe** (protocole habituel) et **« dégradation », toutes classes confondues** (une seule classe, NMS entre classes à IoU 0,7, appliquée de la même façon aux trois modèles), pour séparer « trouver le dégât » de « reconnaître son type ».

### Protocole S4 : analyse d'erreurs (fixé avant les résultats)

- YOLO11s (S1, seed 42), au seuil du F1 choisi sur la validation source (0,18), sur le test source et le test États-Unis ; même appariement que les métriques (même classe, IoU ≥ 0,5).
- Chaque fausse alerte reçoit une cause, par ordre de priorité : **doublon** (recouvre un dégât de même classe déjà validé), **classe** (recouvre à IoU ≥ 0,5 un dégât d'une autre classe), **localisation** (meilleure IoU avec un dégât entre 0,1 et 0,5), **fond** (ne touche aucun dégât).
- Chaque dégât manqué aussi : **classe** (trouvé à IoU ≥ 0,5 mais avec une autre classe), **localisation** (atteint à 0,1 ≤ IoU < 0,5), **manqué** (rien ne le touche).
- Rappel par taille (aire < 0,5 % de l'image, 0,5 à 2 %, > 2 %), par classe et par contraste (écart-type de la luminance dans la boîte, en terciles communs aux deux jeux). IC 95 % par bootstrap des images.
- Galerie : fausses alertes « fond » de plus haut score, et 8 exemples tirés à graine fixe pour chaque autre catégorie.

### Protocole Q4a : plusieurs échelles sans réentraîner (fixé avant les résultats)

- **Origine** : sur 11 photos du Royaume-Uni (test qualitatif de l'agent), les gros nids-de-poule au premier plan et ceux remplis d'eau étaient manqués. Une sonde sur 3 de ces photos (`roadshift.serve.zoomout`), hors de tout jeu d'évaluation, a montré qu'un gros trou sec manqué à l'échelle 1 était détecté (0,56) une fois l'image réduite à 0,25 au centre d'un fond gris ; aucun progrès net pour les trous remplis d'eau.
- **Jeu ajouté** : Kent (Dib et al., 2023, CC BY 4.0), 713 photos de nids-de-poule secs ou remplis d'eau, annoncées comme prises au téléphone au Royaume-Uni, une seule classe (pothole → D40) : 1 152 boîtes, comme annoncé. Beaucoup de vues plongeantes en gros plan, très loin de la caméra embarquée de RDD2022 ; quelques photos semblent prises ailleurs (rues d'allure américaine, observation visuelle). Découpage par blocs de 10 numéros consécutifs, graine 42 : 60 % entraînement (430 images), 10 % validation (70), réservés à une éventuelle Q4b avec réentraînement, 30 % test (213 images, 358 nids-de-poule), jamais utilisé pour un réglage.
- **Annotations** : les XML (Pascal VOC) font foi. Contrôle croisé avec les TXT (YOLO) fournis : centres décalés d'un pixel partout (arrondi), et boîtes sans rapport avec les XML sur 176 images, sans transformation géométrique qui l'explique (miroirs, rotations testés) ; sur les 5 pires cas examinés à l'œil, seules les boîtes XML entourent les nids-de-poule. 4 boîtes XML hors de l'image et 1 boîte d'étiquette inconnue (« o ») sont ignorées (une image se retrouve sans boîte). Détail : `roadshift.data.kent`, fichiers `stats_Kent.json` et `check_Kent.csv`.
- **Méthodes comparées**, avec le modèle déployé (ONNX FP32) : échelle 1 seule, contre échelles 1, 0,5 et 0,25 fusionnées (boîtes ramenées aux coordonnées d'origine, NMS par classe à IoU 0,7, 300 boîtes au plus). Échelles choisies d'après la sonde, pas sur un jeu d'évaluation.
- **Mesures** : test Kent (rappel, précision, F1 et AP50 des nids-de-poule ; les autres classes y sont ignorées car les fissures n'y sont pas annotées), test source et test États-Unis (mAP50, précision, rappel, F1). Seuil du F1 choisi sur la validation source pour chaque méthode ; écarts appariés, IC 95 % par bootstrap des images (1 000 tirages).
- **Règle de décision** : la version multi-échelle n'entre dans la démo, l'API et l'agent que si le gain de rappel sur Kent est significatif (IC entièrement au-dessus de 0) **et** si ni le mAP50 ni la précision ne baissent significativement sur le test source et le test États-Unis.

## Résultats S1 : baselines (Japon + Inde + Tchéquie → test source et États-Unis jamais vus)

Valeurs mesurées, IC à 95 % par bootstrap sur les images de test (1 000 tirages). mAP@50 au sens COCO ; F1 micro « CRDDC » (IoU ≥ 0,5, classe correcte) au seuil de confiance choisi sur la validation source (YOLO11s 0,18 ; RT-DETR-l 0,44). mAP@50-95 : valeur Ultralytics, sans IC.

| Modèle | Params (M) | GFLOPs | Entraînement (min, T4) | Test source mAP@50 | Test source F1 | Test source mAP@50-95 | États-Unis (0-shot) mAP@50 | États-Unis (0-shot) F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 9,4 | 21,7 | 82 | 0,368 [0,347 ; 0,399] | 0,428 [0,405 ; 0,452] | 0,154 | 0,412 [0,368 ; 0,468] | 0,497 [0,479 ; 0,513] |
| RT-DETR-l | 32,8 | 109,9 | 346 | 0,353 [0,326 ; 0,387] | 0,430 [0,404 ; 0,455] | 0,142 | 0,312 [0,276 ; 0,371] | 0,415 [0,397 ; 0,433] |

**Ce que montrent ces mesures** (différences avec IC à 95 % ; `results/comparisons_s1.csv`) :

- **En domaine, pas de différence entre les deux modèles** : YOLO11s − RT-DETR-l = +0,015 [-0,012 ; +0,041] en mAP@50 sur le test source (appariée, mêmes images), et aucun écart significatif sur chacun des trois pays sources. RT-DETR-l a pourtant 3,5 × plus de paramètres, 5 × plus de GFLOPs et un entraînement 4 × plus long.
- **Sur le pays jamais vu, YOLO11s généralise mieux** : +0,100 [+0,058 ; +0,143] en mAP@50 et +0,081 [+0,062 ; +0,100] en F1.
- **Le changement de pays ne fait pas chuter YOLO11s** : États-Unis − test source = +0,044 [-0,012 ; +0,108] en mAP@50 (non significatif) et +0,069 [+0,040 ; +0,098] en F1. Pour RT-DETR-l : -0,041 [-0,092 ; +0,018] (non significatif). L'hypothèse de départ (« un pays jamais vu dégrade fortement la détection ») n'est donc pas vérifiée pour cette cible.

Validation de l'évaluation : avec la même formule d'AP, le module `roadshift.eval` reproduit les mAP@50 d'Ultralytics à 0,0012 près sur les 20 évaluations ; les IC calculés sur Kaggle et recalculés hors Kaggle sont identiques.

### Variance d'entraînement : YOLO11s avec 3 seeds

Même recette, seule la graine d'entraînement change (42, 1, 2). Dernières colonnes : écart apparié avec RT-DETR-l (un seul seed) sur le test États-Unis. Sources : `results/ci_yolo11s*.csv`, `results/comparisons_s1_seeds.csv`.

| Seed | Seuil F1 | Test source mAP@50 | Test source F1 | États-Unis mAP@50 | États-Unis F1 | − RT-DETR-l, États-Unis mAP@50 | − RT-DETR-l, États-Unis F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0,18 | 0,368 [0,347 ; 0,399] | 0,428 [0,405 ; 0,452] | 0,412 [0,368 ; 0,468] | 0,497 [0,479 ; 0,513] | +0,100 [+0,058 ; +0,143] | +0,081 [+0,062 ; +0,100] |
| 1 | 0,16 | 0,356 [0,334 ; 0,387] | 0,423 [0,401 ; 0,445] | 0,383 [0,346 ; 0,434] | 0,470 [0,453 ; 0,486] | +0,071 [+0,029 ; +0,109] | +0,054 [+0,035 ; +0,073] |
| 2 | 0,21 | 0,359 [0,337 ; 0,391] | 0,432 [0,409 ; 0,456] | 0,399 [0,358 ; 0,457] | 0,493 [0,474 ; 0,511] | +0,086 [+0,051 ; +0,126] | +0,077 [+0,058 ; +0,097] |

**Ce que montrent ces mesures** :

- **En domaine, le seed ne change rien de mesurable** : aucun des 3 écarts appariés entre seeds n'est significatif, ni sur le test source ni sur chacun des 3 pays sources.
- **Sur les États-Unis, le seed compte** : mAP@50 de 0,383 à 0,412, F1 de 0,470 à 0,497. L'écart seed 42 − seed 1 est significatif (+0,029 [+0,004 ; +0,056] en mAP@50, +0,027 [+0,014 ; +0,041] en F1), de même que seed 1 − seed 2 en F1 (−0,023 [−0,038 ; −0,009]). Les IC bootstrap, qui ne couvrent que l'aléa de l'échantillon de test, sous-estiment donc l'incertitude d'un run isolé sur le pays cible : un écart d'environ 0,03 entre deux runs uniques peut venir du seul seed.
- **L'avantage de YOLO11s sur RT-DETR-l aux États-Unis tient pour les 3 seeds** (+0,071 à +0,100 en mAP@50, +0,054 à +0,081 en F1, tous significatifs), et le plus petit écart dépasse l'étendue entre seeds de YOLO11s (0,029). La variance de RT-DETR-l, lui, n'est pas mesurée.
- **La hausse du F1 aux États-Unis par rapport au test source se retrouve avec les 3 seeds** (+0,047 à +0,069, toutes significatives) ; en mAP@50, elle n'est significative pour aucun.
- **Le seed 42, point de départ de Q1, Q2 et Q3, est le meilleur des trois sur les États-Unis.** Les gains de Q1 restent cohérents (appariés avec ce même modèle), mais son niveau absolu (0,412) est en haut de la fourchette.

## Résultats Q1 : adapter YOLO11s aux États-Unis avec k images annotées

Fine-tuning du modèle S1 sur les seules images cibles (protocole ci-dessus). Point de départ k = 0 : mAP@50 0,412 sur le test États-Unis. Gains = différence appariée avec k = 0 sur les mêmes images de test (IC 95 % bootstrap) ; pour 50, 200 et 500, étendue sur les 3 tirages d'images et, entre parenthèses, nombre de tirages où l'écart est significatif, **dans un sens ou dans l'autre** (un écart négatif est une perte). Coût d'annotation **estimé** (modèle publié), pas mesuré.

| k images annotées | Coût estimé | mAP@50 États-Unis (moyenne) | Gain mAP@50 États-Unis | Gain F1 États-Unis | Effet sur le test source (mAP@50) |
|---|---:|---:|---:|---:|---:|
| 50 | 0,4 – 1,3 h | 0,390 | -0,032 à -0,005 (0/3) | -0,043 à -0,027 (3/3) | -0,116 à -0,089 (3/3) |
| 200 | 1,3 – 4,9 h | 0,438 | +0,020 à +0,036 (0/3) | -0,028 à +0,004 (1/3) | -0,121 à -0,114 (3/3) |
| 500 | 3,3 – 12,1 h | 0,456 | +0,041 à +0,046 (3/3) | +0,004 à +0,044 (2/3) | -0,138 à -0,126 (3/3) |
| réserve complète (1 495) | 9,8 – 35,7 h | 0,498 | +0,086 (1/1) | +0,045 (1/1) | -0,135 (1/1) |

![Courbe Q1](results/fewshot_curve.png)

*Les barres verticales sont les IC de chaque point pris isolément ; elles se chevauchent alors que les gains appariés du tableau, plus précis (mêmes images), sont significatifs à partir de k = 500.*

**Ce que montrent ces mesures** (`results/fewshot_gains.csv`) :

- **50 images ne suffisent pas** : aucun gain de mAP@50, et le F1 baisse de façon significative sur les 3 tirages.
- **200 images** : gains de mAP@50 positifs mais non significatifs sur les 3 tirages.
- **Gain significatif à partir de 500 images** (≈ 3 à 12 h d'annotation estimées), sur les 3 tirages, d'environ +0,04 de mAP@50 ; la réserve complète (≈ 10 à 36 h) donne le gain le plus net.
- **Oubli massif** : dès 50 images, le fine-tuning sur la seule cible fait perdre ≈ 0,09 à 0,14 de mAP@50 sur les pays sources, de façon significative dans tous les runs. Adapter ainsi le modèle à un nouveau pays le casse pour les anciens.

## Résultats Q1 (suite) : le rejeu d'images sources contre l'oubli (S2b)

Mêmes runs qu'en S2, avec en plus autant d'images du train source que d'images cibles. Écarts appariés (mêmes images de test, IC 95 %) ; étendue sur les tirages et, entre parenthèses, nombre de runs où l'écart est significatif dans un sens ou dans l'autre.

| k | Gain cible vs k=0, cible seule | Gain cible vs k=0, rejeu | Effet source vs k=0, cible seule | Effet source vs k=0, rejeu | Rejeu − cible seule : mAP@50 source | Rejeu − cible seule : F1 cible |
|---|---:|---:|---:|---:|---:|---:|
| 50 | -0,032 à -0,005 (0/3) | -0,065 à +0,008 (1/3) | -0,116 à -0,089 (3/3) | -0,068 à -0,045 (3/3) | +0,034 à +0,058 (3/3) | +0,038 à +0,052 (3/3) |
| 200 | +0,020 à +0,036 (0/3) | +0,001 à +0,023 (0/3) | -0,121 à -0,114 (3/3) | -0,061 à -0,048 (3/3) | +0,060 à +0,066 (3/3) | +0,024 à +0,062 (3/3) |
| 500 | +0,041 à +0,046 (3/3) | +0,043 à +0,059 (3/3) | -0,138 à -0,126 (3/3) | -0,045 à -0,040 (3/3) | +0,084 à +0,096 (3/3) | +0,035 à +0,050 (3/3) |
| réserve (1 495) | +0,086 (1/1) | +0,080 (1/1) | -0,135 (1/1) | -0,007 (0/1) | +0,128 (1/1) | +0,059 (1/1) |

![Rejeu contre cible seule](results/fewshot_curve_replay_vs_target.png)

**Ce que montrent ces mesures** (`results/replay_vs_target_only.csv`, `results/fewshot_gains_replay.csv`) :

- **Le rejeu réduit fortement l'oubli** : à k et tirage égaux, il améliore le mAP@50 sur les pays sources dans les 10 runs, de +0,03 à +0,13. Avec la réserve complète, l'oubli disparaît : mAP@50 source 0,361, écart avec le modèle S1 non significatif.
- **Le gain sur la cible est conservé** : comme sans rejeu, il devient significatif à partir de 500 images (3/3 tirages), et le mAP@50 cible ne diffère pas significativement de la version sans rejeu dans 8 runs sur 10.
- **Le F1 cible est meilleur avec le rejeu dans les 10 runs** (+0,02 à +0,06), probablement parce que le seuil choisi sur la validation source reste mieux calibré quand le modèle continue de voir des images sources.
- Recommandation qui découle de ces mesures : pour adapter le modèle à un nouveau pays, annoter environ 500 images et fine-tuner **avec rejeu**.

## Résultats Q2 : flou de bougé

Modèle S1 (YOLO11s, seed 42), 1 300 images du test source et 1 005 du test États-Unis ; les trois approches sont évaluées sur les mêmes images floutées. mAP@50 au sens COCO (IC 95 % dans `results/blur_scores.csv`) ; F1 au seuil choisi sur la validation source nette de chaque modèle (S1 : 0,18 ; modèle augmenté : 0,15).

| Flou | Source : aucun | Source : Wiener | Source : augmentation | États-Unis : aucun | États-Unis : Wiener | États-Unis : augmentation |
|---|---:|---:|---:|---:|---:|---:|
| net | 0,368 | 0,368 | 0,336 | 0,412 | 0,412 | 0,363 |
| 9 px | 0,119 | 0,216 | 0,216 | 0,066 | 0,267 | 0,186 |
| 15 px | 0,045 | 0,148 | 0,161 | 0,019 | 0,161 | 0,123 |
| 21 px | 0,024 | 0,099 | 0,133 | 0,012 | 0,109 | 0,090 |
| 31 px | 0,014 | 0,052 | 0,089 | 0,007 | 0,063 | 0,058 |

![Courbe Q2](results/blur_curve.png)

**Ce que montrent ces mesures** (`results/blur_gains.csv`) :

- **Sans traitement, le flou détruit la détection** : dès 9 px, le mAP@50 passe de 0,368 à 0,119 sur le test source et de 0,412 à 0,066 aux États-Unis ; à 15 px il ne reste que 0,045 et 0,019. Cette première chute inclut aussi le bruit et le réenregistrement JPEG, absents du niveau « net ».
- **Les deux approches aident à tous les niveaux** : les 16 écarts appariés avec « aucun traitement » (2 approches × 4 niveaux × 2 jeux) sont significatifs, en mAP@50 comme en F1. Exemple à 9 px aux États-Unis : +0,201 [+0,162 ; +0,248] avec Wiener, +0,120 [+0,090 ; +0,158] avec l'augmentation.
- **Aucune ne rattrape le niveau net** : au mieux 0,216 sur le test source et 0,267 aux États-Unis, à 9 px.
- **La meilleure approche dépend du jeu.** Comparaison directe non appariée (les prédictions image par image n'ont pas été exportées) : on ne retient que les cas où les IC 95 % sont disjoints. Aux États-Unis, Wiener donne un meilleur F1 à tous les niveaux (0,343 contre 0,215 à 9 px) ; en mAP@50 ses valeurs sont plus hautes mais les IC se chevauchent. Sur le test source, l'augmentation fait mieux au flou le plus fort (31 px : 0,089 contre 0,052 en mAP@50) ; les deux sont équivalentes à 9 px.
- **L'augmentation coûte sur images nettes** : −0,033 [−0,051 ; −0,015] en mAP@50 sur le test source et −0,049 [−0,085 ; −0,018] aux États-Unis (F1 : −0,025 et −0,067). Ses scores nets (0,336 et 0,363) sont sous ceux des 3 seeds S1 (au plus bas 0,356 et 0,383), donc au-delà de la variance de seed observée, mais il n'y a qu'un entraînement augmenté.
- **Wiener ne change rien aux images nettes, mais suppose le noyau de flou connu** (borne optimiste) et coûte 365 ms par image en médiane (p90 : 499 ms), du même ordre que la détection elle-même sur CPU (Q3). Ce temps a été mesuré en parallèle sur le CPU de la machine GPU de Kaggle, pas dans les conditions de Q3 : c'est un ordre de grandeur.

## Résultats Q3 : déploiement sur CPU

CPU Kaggle (Intel Xeon 2,20 GHz, 4 threads), batch 1, entrée 640 × 640. Latence du modèle seul sur 200 passes ; IC 95 % bootstrap ; F1 au seuil choisi sur la validation source de chaque version (0,18 en FP32, 0,14 en INT8).

| Version | Taille (Mo) | Latence modèle seul, ms (médiane / p90) | mAP@50 test source | F1 test source | mAP@50 États-Unis | F1 États-Unis |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 19,2 | 272 / 279 | 0,368 [0,347 ; 0,399] | 0,428 [0,405 ; 0,452] | 0,412 [0,368 ; 0,468] | 0,497 [0,479 ; 0,513] |
| ONNX FP32 | 37,9 | 204 / 208 | 0,363 [0,341 ; 0,393] | 0,423 [0,399 ; 0,446] | 0,391 [0,347 ; 0,446] | 0,475 [0,457 ; 0,491] |
| ONNX INT8 | 10,1 | 183 / 187 | 0,327 [0,304 ; 0,358] | 0,395 [0,371 ; 0,418] | 0,246 [0,224 ; 0,285] | 0,400 [0,380 ; 0,418] |

Le fichier `.pt` d'Ultralytics stocke les poids en FP16, d'où sa taille inférieure à l'ONNX FP32.

**Ce que montrent ces mesures** (`results/deploy_comparisons.csv`, `results/deploy_latency_kaggle.csv`) :

- **ONNX FP32 est 25 % plus rapide que PyTorch** (204 contre 272 ms). Écart de précision : −0,005 en mAP@50 sur le test source (non significatif), −0,021 [−0,032 ; −0,011] aux États-Unis. Cet écart mêle l'export et la différence d'entrée (bordure jusqu'à 672 × 672 côté PyTorch, voir le protocole) ; ces deux effets ne sont pas séparés.
- **L'INT8 divise la taille par 3,8 mais n'accélère que de 10 %** (183 contre 204 ms).
- **Et il coûte cher en précision, surtout hors domaine** : INT8 − ONNX FP32 = −0,036 [−0,049 ; −0,024] en mAP@50 sur le test source, mais −0,145 [−0,188 ; −0,102] aux États-Unis (F1 : −0,028 et −0,075). Le faïençage (D20) aux États-Unis passe de 0,470 à 0,267. Le modèle INT8 perd aussi la robustesse au changement de pays : États-Unis − test source = −0,081 [−0,117 ; −0,037], contre +0,028 (non significatif) en FP32.
- **Sur ce CPU, la version à déployer est l'ONNX FP32.** Avec cette configuration, l'INT8 ne vaut pas sa perte de précision.
- Deux causes possibles de la perte aux États-Unis, **non testées** : la quantification de la tête de détection et de la convolution DFL (voir la correction du protocole), et une calibration faite uniquement sur des images sources.

## Résultats Q3b : variantes INT8 (exploratoire)

Même CPU Kaggle, mêmes réglages qu'en Q3 ; référence : ONNX FP32. Sources : `results/q3b_*.csv`.

| Variante | Tête | Calibration | Taille (Mo) | Latence médiane (ms) | mAP@50 test source | mAP@50 États-Unis | INT8 − FP32, États-Unis mAP@50 |
|---|---|---|---:|---:|---:|---:|---:|
| ONNX FP32 | — | — | 37,9 | 197 | 0,363 | 0,391 | — |
| `int8_all_src` (= Q3) | INT8 | 200 sources | 10,1 | 182 | 0,327 | 0,246 | −0,145 [−0,188 ; −0,102] |
| `int8_nohead_src` | FP32 | 200 sources | 12,5 | 204 | 0,329 | 0,250 | −0,142 [−0,185 ; −0,097] |
| `int8_all_mix` | INT8 | 100 sources + 100 US | 10,1 | 182 | 0,326 | 0,247 | −0,145 [−0,191 ; −0,103] |
| `int8_nohead_mix` | FP32 | 100 sources + 100 US | 12,5 | 200 | 0,328 | 0,250 | −0,141 [−0,185 ; −0,098] |

**Ce que montrent ces mesures** :

- **Le contrôle reproduit Q3 à l'identique** (mêmes scores et mêmes écarts appariés) : la quantification et l'évaluation sont déterministes.
- **Aucune des deux pistes ne sauve l'INT8.** Les 6 comparaisons appariées entre variantes INT8 sont non significatives, sur les deux jeux, avec des écarts d'au plus 0,004 en mAP@50 et 0,006 en F1. Les quatre variantes perdent toutes environ −0,035 sur le test source et −0,14 aux États-Unis.
- **La perte vient donc d'ailleurs** : ni de la tête de détection, ni du domaine des images de calibration (dans cette configuration : calibration MinMax, 200 images). Le reste du réseau est quantifié dans toutes les variantes, et les nids-de-poule (D40) aux États-Unis tombent de 0,213 à environ 0,06 dans les quatre cas.
- **Garder la tête en FP32 supprime tout gain de vitesse** (200 à 204 ms, contre 197 en FP32) et ajoute 2,4 Mo.
- **La conclusion de Q3 tient** : sur ce CPU, la version à déployer est l'ONNX FP32. Pistes non testées : calibration par percentile ou entropie, analyse couche par couche de la sensibilité à la quantification, entraînement avec quantification simulée (QAT).
- La latence FP32 est de 197 ms ici contre 204 ms en Q3 : environ 3 % de variation d'un run à l'autre sur la même machine Kaggle.
- **Sur un PC personnel** (processeur AMD « Family 25 Model 80 », 4 threads, même outil de mesure) : ONNX FP32 en 123 ms par image en médiane (p90 155 ms), soit 8,1 images par seconde. Seule la version FP32, celle qui est déployée, a été mesurée sur ce PC (`results/deploy_latency_pc.csv`).

## Résultats S4 : référence zero-shot

Grounding DINO et Florence-2, **sans entraînement**, contre YOLO11s (S1, seed 42), sur les mêmes images. Le contrôle YOLO11s redonne exactement S1 (0,368 et 0,412). Le notebook a tourné deux fois (la première session a été perdue avant le téléchargement) : les 12 scores principaux sont identiques à la 4e décimale. Sources : `results/zeroshot_*.csv`.

| mAP@50 (F1) | Test source | États-Unis | Test source, toutes classes | États-Unis, toutes classes |
|---|---:|---:|---:|---:|
| YOLO11s (entraîné, S1) | 0,368 (0,428) | 0,412 (0,497) | 0,418 (0,446) | 0,499 (0,527) |
| Grounding DINO base | 0,022 (0,085) | 0,071 (0,185) | 0,058 (0,148) | 0,263 (0,357) |
| Florence-2 large | 0,002 (0,017) | 0,001 (0,006) | 0,006 (0,038) | 0,002 (0,040) |

**Ce que montrent ces mesures** :

- **Sans entraînement, on est loin du compte.** Aux États-Unis, YOLO11s devance Grounding DINO de +0,341 [+0,297 ; +0,392] en mAP@50 par classe et de +0,312 [+0,288 ; +0,333] en F1. Toutes les comparaisons avec YOLO11s sont significatives, sur les deux jeux et dans les deux lectures.
- **Grounding DINO trouve une partie des dégâts mais en reconnaît mal le type** : aux États-Unis, 0,071 par classe contre 0,263 toutes classes confondues. Même sur cette lecture plus facile, YOLO11s garde +0,236 [+0,211 ; +0,260] en mAP@50 et +0,170 [+0,147 ; +0,193] en F1.
- **Florence-2 échoue presque complètement** : F1 ≤ 0,04 même toutes classes confondues. Ce n'est pas seulement l'absence de score par boîte : il renvoie des boîtes pour presque chaque phrase, y compris sur les images sans aucun dégât (4,8 boîtes par image en moyenne sur les images saines du test Tchéquie), et elles tombent rarement sur un dégât.
- **Grounding DINO fait nettement mieux aux États-Unis que sur le test source** (+0,205 [+0,185 ; +0,226] toutes classes confondues). Hypothèse formulée après le premier résultat, avant ce test : le test source compte 48 % d'images sans dégât (0 % aux États-Unis), sources de fausses alertes. Testée par pays sur les images avec au moins un dégât (`results/zeroshot_scores_by_country.csv`, prédictions filtrées, sans nouvelle inférence) : retirer les routes saines aide (toutes classes confondues : Tchéquie 0,033 → 0,083, Inde 0,045 → 0,074, Japon 0,094 → 0,117), mais reste loin de 0,263. **L'hypothèse n'explique qu'une partie de l'écart.** Ni la taille des boîtes (aire médiane 1,7 % de l'image aux États-Unis, 1,1 à 2,8 % ailleurs) ni le mélange des classes ne l'expliquent non plus : même en fissures longitudinales (D00), Grounding DINO obtient 0,185 aux États-Unis contre 0,043 à 0,078 ailleurs. La cause reste inexpliquée.
- **Conclusion pratique** : avec ces phrases, un détecteur zero-shot ne remplace pas un détecteur entraîné, même entraîné sur d'autres pays. Le constat porte sur un seul jeu de phrases (voir Limites).

## Résultats S4 : analyse d'erreurs de YOLO11s

Au seuil du F1 (0,18). Sources : `results/errors/errors_summary.csv` (parts et IC), tables boîte par boîte dans `results/errors/`. Précision et rappel redonnent exactement les F1 de S1 (0,428 et 0,497).

| | Test source | États-Unis |
|---|---:|---:|
| Précision | 0,459 [0,431 ; 0,484] | 0,493 [0,474 ; 0,511] |
| Rappel | 0,401 [0,374 ; 0,428] | 0,501 [0,481 ; 0,522] |
| **Fausses alertes** (part) | 643 | 1 203 |
| localisation | 49 % [45 ; 54] | 46 % [43 ; 49] |
| fond | 30 % [26 ; 35] | 27 % [24 ; 30] |
| doublon | 15 % [12 ; 18] | 19 % [17 ; 21] |
| classe | 6 % [4 ; 8] | 8 % [6 ; 10] |
| **Dégâts manqués** (part) | 815 | 1 165 |
| manqué (rien ne le touche) | 70 % [66 ; 74] | 65 % [62 ; 68] |
| localisation | 28 % [24 ; 31] | 29 % [26 ; 32] |
| classe | 3 % [2 ; 4] | 6 % [4 ; 7] |

| Rappel | Test source | États-Unis |
|---|---:|---:|
| petits dégâts (< 0,5 % de l'image) | 0,289 [0,229 ; 0,356] | 0,460 [0,402 ; 0,517] |
| moyens (0,5 à 2 %) | 0,332 [0,288 ; 0,377] | 0,479 [0,448 ; 0,510] |
| grands (> 2 %) | 0,494 [0,454 ; 0,537] | 0,534 [0,505 ; 0,566] |
| D00 fissure longitudinale | 0,409 [0,356 ; 0,462] | 0,597 [0,570 ; 0,623] |
| D10 fissure transversale | 0,197 [0,144 ; 0,252] | 0,275 [0,239 ; 0,308] |
| D20 faïençage | 0,571 [0,524 ; 0,622] | 0,705 [0,636 ; 0,778] |
| D40 nid-de-poule | 0,318 [0,261 ; 0,375] | 0,391 [0,182 ; 0,607] (23 dégâts) |
| contraste faible (< 14,3) | 0,346 [0,305 ; 0,387] | 0,547 [0,512 ; 0,588] |
| contraste moyen | 0,398 [0,344 ; 0,458] | 0,531 [0,499 ; 0,566] |
| contraste fort (> 20,5) | 0,472 [0,426 ; 0,520] | 0,427 [0,395 ; 0,460] |

**Ce que montrent ces mesures** :

- **La plupart des dégâts manqués ne sont pas vus du tout** : deux sur trois ne sont touchés par aucune prédiction, dans les deux domaines. Les confusions de classe sont rares (3 à 6 %).
- **La localisation est la première cause de fausses alertes** (près de la moitié) et la deuxième de dégâts manqués (environ 28 %) : le modèle trouve la zone abîmée, mais sa boîte recouvre mal celle de l'annotation (IoU médiane de 0,33 pour ces fausses alertes aux États-Unis). Une piste, à vérifier sur la galerie : la façon d'annoter les longues fissures (une boîte ou plusieurs) n'est pas toujours la même.
- **Les fissures transversales (D10) sont le point faible**, dans les deux domaines (rappel 0,20 et 0,28, le plus bas des quatre classes).
- **Les petits dégâts sont plus durs sur le test source** (rappel 0,29 contre 0,49 pour les grands, IC disjoints) ; aux États-Unis, l'écart est plus faible (0,46 contre 0,53) et les IC se chevauchent.
- **Un doublon sur cinq fausses alertes aux États-Unis** : deux boîtes de même classe sur le même dégât, que la NMS d'Ultralytics (IoU 0,7) laisse passer.
- **Le contraste joue en sens inverse selon le jeu** : sur le test source, les dégâts les plus contrastés sont mieux détectés (0,35 → 0,47) ; aux États-Unis, ils le sont moins (0,55 → 0,43), IC disjoints dans les deux cas. Découpage descriptif, non prévu au protocole : la mesure retenue (écart-type de la luminance dans la boîte) augmente aussi avec la taille de la boîte et dépend de la classe. Côté source, la hausse vient surtout du faïençage (D20, plus fréquent et mieux détecté parmi les dégâts contrastés) ; aux États-Unis, la baisse se voit à l'intérieur même des deux classes majoritaires (D00 0,67 → 0,50, D10 0,32 → 0,17). **Cause inexpliquée** ; cette mesure du contraste n'est pas une mesure propre de la visibilité.
- **Galerie** (`results/errors/gallery_*.jpg`, 8 exemples par catégorie, lecture qualitative, pas un comptage) : les fausses alertes de localisation montrent souvent une grande boîte prédite là où l'annotation découpe un réseau de fissures en plusieurs petites boîtes, ou l'inverse, ce qui va dans le sens de la piste ci-dessus ; plusieurs fausses alertes « fond » tombent sur des éléments de chaussée (plaque d'égout prise pour un nid-de-poule, ombres, rapiéçages) ; les dégâts manqués sont surtout de fines fissures transversales, souvent lointaines.

![Fausses alertes de localisation, États-Unis](results/errors/gallery_test_United_States_fausse_alerte_localisation.jpg)

*Vert : dégâts annotés ; orange : prédictions au seuil 0,18 ; trait épais : l'exemple. Images RDD2022 (CC BY 4.0) ; celles des États-Unis proviennent de Google Street View.*

## Résultats Q4a : plusieurs échelles sans réentraîner

**Décision, selon la règle fixée à l'avance : non adoptée.** Analyser chaque photo à trois échelles double presque le rappel sur les gros plans de nids-de-poule (Kent), mais ajoute des fausses alertes sur les vues de RDD2022 : la précision baisse significativement sur le test source et sur le test États-Unis. La démo, l'API et l'agent restent à l'échelle 1.

| Jeu | Images (boîtes) | Rappel | Précision | F1 | mAP@50 |
|---|---:|---|---|---|---|
| Test source | 1 300 (1 360) | 0,395 → **0,446** | 0,457 → **0,372** | 0,424 → 0,405 | 0,363 → 0,355 |
| Test États-Unis | 1 005 (2 333) | 0,464 → **0,502** | 0,487 → **0,391** | 0,475 → 0,440 | 0,390 → 0,375 |
| Test Kent (D40 seule) | 213 (358) | 0,226 → **0,433** | 0,286 → 0,323 | 0,253 → 0,370 | 0,198 → 0,331 |

Échelle 1 → échelles 1, 0,5 et 0,25 fusionnées ; modèle déployé (ONNX FP32), seuil du F1 choisi sur la validation source (0,18 pour les deux méthodes). Sur Kent, le mAP@50 est l'AP@50 de D40. Contrôle : à l'échelle 1, on retrouve le score ONNX FP32 de Q3 à 0,0012 près (0,3626 contre 0,3630 sur le test source ; 0,3899 contre 0,3911 aux États-Unis).

![Écarts appariés Q4a](results/q4a_diffs.png)

- **Gros plans (Kent)** : rappel +0,207 [+0,164 ; +0,249], AP@50 +0,133 [+0,097 ; +0,168], F1 +0,117 [+0,083 ; +0,151] ; la précision ne change pas significativement (+0,037 [−0,0005 ; +0,075]). Les échelles réduites rendent aux gros trous la taille apparente des dégâts de RDD2022.
- **Vues de RDD2022** : le rappel progresse aussi (+0,051 sur le test source, +0,039 aux États-Unis), mais la précision chute (−0,085 [−0,100 ; −0,070] et −0,096 [−0,108 ; −0,086]) : le F1 baisse sur les deux tests, et le mAP@50 aussi aux États-Unis (−0,015 [−0,028 ; −0,005] ; −0,008, non significatif, sur le test source).
- **Règle de décision** : la condition sur Kent est remplie, celle sur RDD2022 ne l'est pas (trois baisses significatives : précision source, précision et mAP@50 États-Unis). Le compromis dépend de l'usage : la règle protège l'usage prévu (vues depuis un véhicule).
- **Même à trois échelles, plus de la moitié des nids-de-poule de Kent restent manqués** (rappel 0,433). Beaucoup de photos de Kent sont des vues plongeantes, absentes de RDD2022 : la vraie correction passe par des données de ce type (Q4b, réentraînement avec rejeu), pas par l'inférence seule.
- **Coût** : latence × 3,0 en médiane, sur PC (196,5 → 592,3 ms par photo, 100 photos de Kent) comme sur Kaggle (162,8 → 491,4 ms, 3 867 images), pré- et post-traitement compris. Ces valeurs ne se comparent pas à celles de Q3 (modèle seul, autre session).
- **Non testé** (serait exploratoire, car décidé après ces résultats) : un seuil plus haut pour la version multi-échelle, d'autres jeux d'échelles, ou le choix de l'échelle selon le type de photo.

Fichiers : `results/q4a_scores.csv`, `q4a_comparisons.csv`, `q4a_decision.json`, `q4a_kent_stats.json`, `q4a_timings_kaggle.csv`, `q4a_latency_pc.json`.

## API et démo

Le modèle déployé est l'**ONNX FP32** retenu en Q3. Le service n'utilise ni PyTorch ni Ultralytics : onnxruntime, numpy et OpenCV seulement (`src/roadshift/serve/`). Le prétraitement (letterbox) et le post-traitement (seuil, NMS par classe, retour aux coordonnées de l'image) d'Ultralytics y sont réécrits. **Équivalence vérifiée sur le vrai modèle** : 1 052 boîtes sur 1 052 identiques à celles d'Ultralytics (même classe, score à 0,002 près, coordonnées à 0,05 pixel près), sur 7 tailles d'images dont 5 non carrées ; le test `tests/test_serve.py` refait cette comparaison sur un mini-modèle quand Ultralytics est installé.

**API** (FastAPI) : `GET /health`, `GET /model` (classes, seuil, empreinte du modèle), `POST /predict` (photo JPEG, PNG ou WebP ; paramètre `conf`, 0,18 par défaut = seuil du F1). Réponse : boîtes en pixels de l'image d'origine, classe, description, score, temps d'inférence.

```bash
# en local (le modèle sort du notebook 04)
pip install -e ".[serve]"
ROADSHIFT_MODEL=models/yolo11s_s1_fp32.onnx uvicorn roadshift.serve.api:app --port 8000
curl -F "file=@route.jpg" "http://localhost:8000/predict"

# avec Docker (le modèle est monté en lecture seule, il n'est pas dans l'image)
docker build -t road-damage-shift-api .
docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" road-damage-shift-api
```

La CI construit l'image Docker à chaque push et vérifie qu'elle répond (mini-modèle ONNX aux boîtes connues, `tests/tiny_yolo.py`).

**Démo en ligne** ([Hugging Face Spaces](https://huggingface.co/spaces/YounesElMajdoubi/road-damage-shift), page statique) : le même modèle ONNX tourne **dans le navigateur** avec onnxruntime-web, sans serveur ; la photo ne quitte pas l'appareil. Le prétraitement et le post-traitement sont portés en JavaScript (`space/detector.js`) et vérifiés contre le détecteur Python sur le vrai modèle : détections identiques sur une vraie photo de route (4 au seuil 0,18, 25 au seuil 0,05 : mêmes classes, scores à 0,001 près, boîtes à 0,1 pixel près) ; sur 7 tailles d'images à des seuils quasi nuls, 1 047 boîtes sur 1 052 identiques. Seul écart connu : le redimensionnement reproduit celui d'OpenCV au pixel près, sauf sur la première et la dernière ligne d'une image agrandie (au plus 1 niveau de gris). Tests : `node --test tests/web/detector.test.mjs` (CI).

**Démo locale** (Gradio) : déposer une photo, voir les dégradations encadrées avec leur classe et leur score, régler le seuil.

```bash
pip install -e ".[demo]"
ROADSHIFT_MODEL=models/yolo11s_s1_fp32.onnx python -m roadshift.serve.demo
```

## Agent de rapport d'inspection (LangGraph)

À partir d'un dossier de photos d'une route, l'agent produit un rapport Markdown (synthèse, détections par classe, tronçons si les photos forment une séquence datée, images prioritaires annotées, limites) et un fichier JSON des détections (`src/roadshift/agent/`).

```
detect → aggregate → write → verify ──(problèmes, essais restants)──→ write
                                    └─(vérifié, ou essais épuisés)──→ fin (synthèse automatique si échec)
```

- **detect** : le détecteur ONNX du projet ; les coordonnées GPS et la date des photos sont lues dans leurs métadonnées EXIF quand elles existent.
- **aggregate** : comptages par classe, tronçons d'images consécutives (seulement si toutes les photos ont une date de prise de vue : des photos sans lien entre elles ne forment pas un trajet), images prioritaires (nid-de-poule, puis nombre de détections, puis score : règle simple, pas une mesure de gravité), entièrement en Python.
- **write** : un modèle de langage (LiteLLM : DeepSeek, Ollama, OpenAI…) rédige la synthèse à partir de ces seuls faits.
- **verify** : chaque nombre (en chiffres, ou en lettres de « deux » à « vingt ») et chaque nom d'image cités doivent figurer dans les faits ; sinon, nouvelle rédaction avec la liste des erreurs (2 au plus), puis, en cas d'échec, synthèse calculée directement à partir des données. Le rapport indique toujours laquelle des deux il contient.

Les tableaux du rapport sont produits par le code, exacts par construction ; seule la synthèse est rédigée. Testé avec de faux modèles de langage au comportement connu (honnête, qui invente une fois puis se corrige, qui invente toujours) et, de bout en bout, avec le vrai modèle ONNX, une vraie photo et LiteLLM (mode `mock_response`, sans réseau) : le nombre inventé est repéré et le rapport bascule sur la synthèse automatique. **Limite** : la vérification contrôle les nombres et les noms d'images cités, pas le sens des phrases (un nombre exact attribué à la mauvaise chose passerait). Premier essai réel (DeepSeek, 11 photos) : synthèse vérifiée dès la première rédaction, une fois corrigé un défaut du vérificateur (les longitudes négatives étaient lues sans leur signe, et un texte exact était refusé).

```bash
pip install -e ".[agent]"
export DEEPSEEK_API_KEY=...        # ou un modèle local : --llm ollama/llama3.1
python -m roadshift.agent.report --images photos/ --model models/yolo11s_s1_fp32.onnx \
    --llm deepseek/deepseek-chat --out rapport/
```

## Reproduire

```bash
pip install -e ".[dev,train]"
pytest
python -m roadshift.data.convert --config configs/default.yaml --raw-root <dossier RDD2022>
```
Entraînement : `notebooks/01_baselines_kaggle.ipynb` (GPU T4 Kaggle). IC et comparaisons à partir des sorties d'un run :
```bash
python -m roadshift.eval.report  --runs-dir <run>/ultralytics_run --data <dataset_meta> --model yolo11s --out results/ci_yolo11s.csv
python -m roadshift.eval.compare --run yolo11s=<run_yolo> --run rtdetr_l=<run_rtdetr> --data <dataset_meta> --out results/comparisons_s1.csv
```
Q1 : `notebooks/02_fewshot_kaggle.ipynb` (`MODE = "target_only"` ou `"replay"`), puis `python -m roadshift.fewshot.gains` et `python -m roadshift.fewshot.plot`.
Q2 : `notebooks/03_blur_kaggle.ipynb` (jeux floutés : `python -m roadshift.blur.build` ; rapport : `python -m roadshift.blur.report`).
Analyse d'erreurs (S4) : `python -m roadshift.eval.errors --run <run YOLO11s> --data <dataset> --conf 0.18 --out-dir results/errors`, puis `notebooks/07_errors_kaggle.ipynb` (sans GPU) pour le contraste et la galerie.
Zero-shot (S4) : `notebooks/06_zeroshot_kaggle.ipynb` (GPU), ou `python -m roadshift.zeroshot.run --model grounding_dino --data <dataset> --out runs_zeroshot/grounding_dino` (extra `zeroshot`), puis `roadshift.eval.report` / `compare` avec `--agnostic` pour la lecture toutes classes confondues ; tests par pays sans nouvelle inférence : `python -m roadshift.eval.subsets --run <run> --data <dataset> --to-tags test_Japan test_Japan_pos ...`.
Q4a : `notebooks/08_q4a_multiscale_kaggle.ipynb` (CPU seul) ; jeu de Kent : `python -m roadshift.data.kent --raw <dossier Kent> --out <dataset>` ; prédictions : `python -m roadshift.serve.multiscale predict --data <dataset> --tags source_val source_test test_United_States test_Kent --out runs_q4a` ; latence : `python -m roadshift.serve.multiscale bench --images <dossier de photos>` ; figure : `python -m roadshift.serve.multiscale plot`.
Q3 : `notebooks/04_deploy_cpu_kaggle.ipynb` (CPU seul) ; Q3b : `notebooks/05_int8_variants_kaggle.ipynb` ; latence sur une autre machine :
```bash
python -m roadshift.deploy.bench --models yolo11s_s1.pt yolo11s_s1_fp32.onnx yolo11s_s1_int8.onnx --threads <cœurs> --out results/deploy_latency_pc.csv
```

## Limites

- Les métadonnées de trajet (GPS, séquence) ne sont pas publiées : le découpage par blocs réduit la fuite sans la garantir.
- Le sous-ensemble États-Unis de RDD2022 ne contient **aucune image sans dégât** (0 / 4 805 XML sans objet, contre 8 % au Japon, 51 % en Inde et 62 % en Tchéquie). Les fausses alertes sur route saine ne sont donc pas mesurables sur le pays cible ; chaque test source est aussi évalué restreint aux images avec au moins un dégât (`*_pos`) pour une comparaison à conditions égales.
- Distribution des classes très différente entre pays (ex. 23 nids-de-poule D40 seulement dans le test États-Unis) : les métriques par classe sur le pays cible sont rapportées avec leur intervalle de confiance.
- **Variance d'entraînement partiellement mesurée** : YOLO11s a 3 seeds (42, 1 et 2), RT-DETR-l un seul (≈ 6 h de GPU par run). Les IC bootstrap couvrent l'aléa de l'échantillon de test, pas celui de l'entraînement ; or, sur les États-Unis, deux seeds de YOLO11s diffèrent déjà significativement (≈ 0,03 de mAP@50).
- **Q1, graine de fine-tuning unique** : la variance mesurée vient du choix des images, pas de l'entraînement. Vu l'écart entre seeds en S1 (≈ 0,03 sur les États-Unis), les gains de k = 200 (+0,02 à +0,04) ne se distinguent pas d'un effet de seed, et celui de k = 500 (≈ +0,04 à +0,05) n'en est que modérément au-dessus.
- **Même budget, pas l'optimum de chaque modèle** : à 50 epochs, la validation de YOLO11s progresse encore (meilleur epoch = 50) alors que RT-DETR-l plafonne (meilleur epoch = 47).
- **Recette de RT-DETR-l modifiée après un incident** : avec le lr « auto » d'Ultralytics (0,00125) en AMP, l'entraînement a divergé (NaN dès l'epoch 6, arrêt après 5 h 43) ; relancé avec le lr de sa recette d'origine (1e-4), sans NaN. Les deux runs n'ont donc pas exactement le même commit (seule la ligne RT-DETR de la config diffère).
- **Petits effectifs par classe** : 2 boîtes D10 dans le test Inde (son mAP@50 est très instable : IC de l'écart entre modèles [−0,137 ; +0,267]) et 23 boîtes D40 dans le test États-Unis. Les AP par classe de ces cas ne sont pas interprétables.
- **Q1, deux recettes seulement** : cible seule et rejeu 1:1, avec 30 epochs et lr / 10 ; d'autres ratios de rejeu ou d'autres durées n'ont pas été testés. Le seuil du F1, fixé sur la validation source, peut être mal calibré pour la cible après fine-tuning, ce qui pénalise surtout le F1 sans rejeu.
- **Q2, le niveau « net » n'a ni bruit ni réenregistrement JPEG** : la chute entre « net » et 9 px mêle le flou et ces deux dégradations légères.
- **Q2, augmentation contre Wiener non appariée** : les prédictions image par image n'ont pas été exportées ; seuls les cas où les IC sont disjoints sont retenus, ce qui est prudent mais peut manquer des écarts réels.
- **Q2, un seul entraînement augmenté** (seed 42), avec Ultralytics 8.4.218 alors que le modèle S1 a été entraîné avec 8.4.216 ; même recette par ailleurs. La combinaison augmentation + Wiener et l'estimation du noyau de flou n'ont pas été testées.
- **Zero-shot, un seul jeu de phrases**, fixé a priori et jamais ajusté : d'autres formulations (synonymes, descriptions plus longues) pourraient faire mieux, mais les choisir sur un jeu de test serait tricher. Florence-2 n'a pas de score par boîte, ce qui pénalise son mAP (son F1 est la lecture juste).
- **Zero-shot, révision exacte des poids non enregistrée pour ce run** (`transformers` 5 n'expose plus le commit du checkpoint ; corrigé pour les runs suivants). Run du 2 décembre 2026, identifiants `IDEA-Research/grounding-dino-base` et `florence-community/Florence-2-large`. Ultralytics 8.4.225 pour la réévaluation de YOLO11s (contrôle identique à S1).
- **Analyse d'erreurs, mesure du contraste confondue** avec la taille de la boîte et la classe (voir les résultats) ; une mesure locale (dégât contre chaussée voisine) serait plus juste.
- **Analyse d'erreurs à un seul seuil** (0,18, celui du F1) et pour un seul modèle (seed 42) : la répartition des causes change avec le seuil.
- **Gros plans de nids-de-poule** : sur le test Kent (photos au téléphone, souvent plongeantes), le modèle déployé ne retrouve que 23 % des nids-de-poule (rappel 0,226 ; 0,433 en analysant trois échelles, non retenu, voir Q4a). Sur 11 photos du Royaume-Uni examinées à l'œil, les trous remplis d'eau étaient manqués, même en réduisant l'image.
- **Q4a, test Kent imparfait** : beaucoup de vues plongeantes (loin de l'usage prévu), quelques photos qui semblent prises hors du Royaume-Uni, fissures non annotées (seules les prédictions D40 y sont comptées). Échelles choisies d'après 3 photos, un seul seuil (celui du F1) ; aucune variante réglée après coup.
- **Q3, deux CPU mesurés** (Kaggle, Xeon 2,20 GHz ; un PC AMD, FP32 seulement) : le gain de vitesse de l'INT8 dépend des instructions du processeur et n'a été mesuré que sur Kaggle. Quatre configurations INT8 testées (Q3b), toutes avec une calibration MinMax ; percentile, entropie et QAT non testés.

## Licences

- Code : AGPL-3.0, par cohérence avec **Ultralytics (AGPL-3.0)**, dont ce projet dépend pour YOLO11 et RT-DETR. Les poids entraînés relèvent aussi de l'AGPL : exposer l'API à des tiers oblige à leur donner accès au code source (ce dépôt). Un usage commercial fermé nécessiterait une licence Ultralytics Enterprise.
- Modèles zero-shot (non redistribués, téléchargés depuis Hugging Face) : Grounding DINO (Apache-2.0), Florence-2 (MIT).
- Données : RDD2022 (Arya et al., 2024), licence **CC BY 4.0**, téléchargées depuis le dépôt figshare officiel (article 21431547, intégrité vérifiée par MD5). Le serveur S3 du challenge n'est plus accessible publiquement.

## Citation des données

Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*.

Dib, J., Sirlantzis, K., & Howells, G. (2023). An annotated water-filled, and dry potholes dataset for deep learning applications. *Data in Brief*, 48, 109206. Données : Mendeley Data, doi:10.17632/tp95cdvgm8.1 (CC BY 4.0).
