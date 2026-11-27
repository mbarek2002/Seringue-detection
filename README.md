# Détection et identification de seringues — YOLO-pose

Projet fil rouge M1 MIAS. À partir d'une photo, le modèle :

- **détecte** chaque seringue (boîte englobante) ;
- identifie son **type** : 10, 20 ou 60 ml ;
- reconnaît la **couleur du liquide** : marron, orange, transparent (ou seringue vide) ;
- estime le **volume** à partir de 3 points clés placés sur l'échelle graduée
  (`grad_0`, `grad_max`, `niveau`) :

      volume = capacité × position du niveau entre grad_0 (0) et grad_max (1)

**Modèle retenu :** YOLO11n-pose (`modele_final/best.pt`). Sur le jeu de test (51 images) :
51/51 seringues détectées, type correct à 96 %, couleur correcte à 92 %, erreur de volume
médiane de 0,78 ml (par rapport aux points annotés).

---

## 1. Installation

Python 3.10 ou plus récent. Une carte graphique NVIDIA est recommandée pour l'entraînement
(la prédiction fonctionne aussi sur processeur).

```bash
git clone <url-du-depot>
cd seringue
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Sous Windows, lancer les scripts avec `python -X utf8 ...` pour un affichage correct des accents.
Les poids pré-entraînés (`yolo11n-pose.pt`, etc.) sont téléchargés automatiquement au premier
entraînement.

## 2. Données

| Élément | Emplacement | Dans le dépôt Git |
|---|---|---|
| Annotations CVAT (« CVAT for images 1.1 »), 337 images | `data annotated/annotation.xml` | oui |
| Images d'origine (347 fichiers : `IMG_*`, `frame*`, `T_IMG_*`) | `Images/` | **non** (≈ 400 Mo) |
| Poids du modèle retenu | `modele_final/best.pt` | oui |

Les images ne sont pas versionnées : les placer dans le dossier `Images/` à la racine du projet
avant de lancer l'étape 1. Elles ne sont nécessaires que pour reconstruire le dataset et
réentraîner ; **la prédiction avec le modèle final n'en a pas besoin**.

---

## 3. Utilisation rapide : prédire avec le modèle final

```bash
python scripts/07_predire.py --poids modele_final/best.pt --source chemin/vers/image.jpg
python scripts/07_predire.py --poids modele_final/best.pt --source chemin/vers/dossier/
```

Options : `--conf 0.25` (seuil de confiance), `--device 0` (GPU) ou `--device cpu`.

Résultats dans `resultats/predictions/` :
- une image annotée par photo (boîtes, type, couleur, volume, 3 points clés) ;
- `predictions.csv` : une ligne par seringue (type, capacité, couleur, volume, confiance).

### Tester sur une seule photo (résultats détaillés)

```bash
python scripts/analyser_photo.py chemin/vers/photo.jpg
python scripts/analyser_photo.py chemin/vers/photo.jpg --device cpu    # sans GPU
```

Le modèle final (`modele_final/best.pt`) est utilisé par défaut. Pour chaque seringue
détectée, le script affiche :

- le **type** (10, 20 ou 60 ml) et la confiance ;
- la **boîte englobante** en pixels (x1, y1, x2, y2) ;
- les **3 points clés** en pixels : `grad_0`, `grad_max`, `niveau` ;
- la **couleur du liquide** et la boîte du liquide ;
- le **volume** estimé (en ml).

Exemple de sortie :

```
Seringue 1 : seringue_10 (confiance 0.96)
  Boîte (x1, y1, x2, y2) : [3, 20, 100, 455]
  grad_0   : (52, 49)
  grad_max : (59, 269)
  niveau   : (57, 136)
  Couleur du liquide : transparent
  Volume : 3.9 ml / 10 ml
```

Résultats dans `resultats/analyse/` : `<photo>.jpg` (image annotée) et `<photo>.json`
(tous les résultats détaillés).

---

## 4. Reproduire tout le projet, étape par étape

Chaque script affiche à la fin la commande de l'étape suivante. Les étapes 4, 5 et 6 demandent
un GPU (environ 15 minutes par entraînement sur une RTX 3050).

### Étape 1 — Construire le dataset (chapitre 4)

```bash
python scripts/01_preparer_dataset.py
```

Lit `data annotated/annotation.xml`, convertit les annotations au format YOLO-pose, redresse et
réduit les images (1280 px), puis découpe en entraînement / validation / test (70 / 15 / 15)
**par groupes d'images voisines**. La seringue de 10 ml est dupliquée ×3 dans l'entraînement.
Résultat : `dataset/` (235 / 51 / 51 images) avec `data.yaml` et `manifest.csv`.

### Étape 2 — Vérifier le dataset (chapitre 4.4)

```bash
python scripts/02_verifier_dataset.py            # --toutes : redessine toutes les images
```

Contrôle les fichiers, les 3 points de chaque seringue, la position du niveau et l'inclusion des
liquides. Les annotations redessinées sont dans `resultats/verification/`.

### Étape 3 — Statistiques du dataset (chapitres 2 et 4)

```bash
python scripts/03_statistiques.py
```

Figures et tableaux de répartition des classes dans `resultats/figures/` et `resultats/tableaux/`.

### Étape 4 — Comparer 3 modèles (chapitre 5)

```bash
python scripts/04_entrainer_modeles.py --device 0
```

Entraîne YOLOv8n, YOLO11n et YOLO26n-pose dans les mêmes conditions (200 epochs).
Résultats : `runs/modeles/<modele>/`, `resultats/tableaux/comparaison_modeles.csv`,
`resultats/figures/comparaison_modeles_courbes.png`.
Essai rapide : `python scripts/04_entrainer_modeles.py --epochs 3 --modeles yolo11n-pose.pt`.

### Étape 5 — Étudier les hyperparamètres (chapitre 6)

```bash
python scripts/05_hyperparametres.py --etude all --device 0
# ou une étude à la fois : --etude epochs batch imgsz lr0 augmentation
```

Fait varier un seul réglage à la fois (11 entraînements au total).
Résultats : `runs/hyperparametres/`, `resultats/tableaux/hyperparam_*.csv`.

### Étape 6 — Évaluer un modèle (chapitre 7)

```bash
python scripts/06_evaluer.py --poids modele_final/best.pt --device 0
```

Sur le jeu de test : précision, rappel, F1, mAP, matrices de confusion, IoU, type, couleur et
erreur de volume. Résultats : `resultats/evaluation/<modele>_test/` (`eval_resume.csv`,
`eval_par_image.csv`, matrices type et couleur, images réel / prédit).

### Étape 7 — Prédire sur des images (chapitre 9)

```bash
python scripts/07_predire.py --poids modele_final/best.pt     # par défaut : le jeu de test
```

---

## 5. Comparaison avec Roboflow (chapitre 8)

Les recettes d'entraînement des versions Roboflow sont reproduites sur notre dataset.

```bash
# Dataset aux images étirées (mode « Stretch » de Roboflow), pour V1 et V2
python scripts/roboflow/09_dataset_stretch.py

# Modèle final (configuration de référence)
python scripts/roboflow/08_iteration.py --nom fusion_D --device 0 --param epochs=200 patience=50 pose=24 degrees=0 shear=0 perspective=0 flipud=0

# Recette V1 (YOLO26s, images étirées)
python scripts/roboflow/08_iteration.py --nom roboflow_V1 --device 0 --modele yolo26s-pose.pt --dataset dataset_stretch --flou 0.25 --gris 0.01 --param epochs=150 patience=150 pose=24 degrees=0 flipud=0 perspective=0 fliplr=0.5 hsv_v=0.25 hsv_s=0.25 hsv_h=0.04 shear=10 translate=0.1 scale=0.2 mosaic=1

# Recette V2 (YOLO11s, images étirées, gris 8 % seulement)
python scripts/roboflow/08_iteration.py --nom roboflow_V2 --device 0 --modele yolo11s-pose.pt --dataset dataset_stretch --gris 0.08 --param epochs=100 patience=100 pose=24 degrees=0 flipud=0 perspective=0 fliplr=0 hsv_v=0 hsv_s=0 hsv_h=0 shear=0 translate=0 scale=0 mosaic=0 close_mosaic=0

# Recette V3 (YOLO26s)
python scripts/roboflow/08_iteration.py --nom roboflow_V3 --device 0 --modele yolo26s-pose.pt --flou 0.25 --gris 0.01 --param epochs=100 patience=100 pose=24 degrees=0 flipud=0 perspective=0 fliplr=0.5 hsv_v=0.15 hsv_s=0.25 hsv_h=0.04 shear=0 translate=0.1 scale=0.2 mosaic=1
```

Chaque commande entraîne, évalue sur le jeu de test et ajoute une ligne dans
`resultats/tableaux/iterations.csv`.

---

## 6. Réglages

Tous les réglages sont dans `scripts/commun/config.py` : chemins, classes, points clés, taille
des images, proportions du découpage, sur-échantillonnage, augmentation, configuration de
référence et valeurs testées dans l'étude des hyperparamètres.

Les entraînements sont reproductibles (graine fixe, mode déterministe). Un entraînement déjà
terminé n'est pas relancé : les scripts 04, 05 et 08 reprennent là où ils se sont arrêtés.

## 7. Structure du projet

    data annotated/           annotation.xml : seule source des annotations
    Images/                   images d'origine (non versionnées)
    modele_final/             best.pt : poids du modèle retenu (YOLO11n-pose)
    scripts/
      01 → 07                 étapes principales, dans l'ordre du rapport
      roboflow/               08_iteration.py, 09_dataset_stretch.py (chapitre 8)
      commun/                 config.py, outils.py, volume.py, entrainement.py
    resultats/                figures/, tableaux/, evaluation/ (+ fichiers générés)
    dataset/, dataset_stretch/, runs/    générés par les scripts (non versionnés)
    requirements.txt
