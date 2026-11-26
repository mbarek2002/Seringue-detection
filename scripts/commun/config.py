"""Configuration centrale du projet : chemins, classes, points clés, hyperparamètres.

Tous les autres scripts importent ce fichier. Pour changer un réglage (classes,
augmentation, configuration de référence...), c'est ici qu'il faut le faire.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parents[2]   # scripts/commun/config.py -> racine du projet

# Fichier UNIQUE des annotations (export « CVAT for images 1.1 ») : 337 images =
#   275 images de la base initiale (photos IMG_* + images de vidéo frame*)
#   + 62 photos complémentaires T_IMG_* (seconde séance, renommées pour éviter les collisions)
CVAT_EXPORT = RACINE / "data annotated"
ANNOTATIONS_XML = CVAT_EXPORT / "annotation.xml"

# Dossier UNIQUE des images d'origine (347 images) :
#   177 photos IMG_*.jpeg + 108 images de vidéo frame*_crop0.jpg (dont 10 floues, non annotées)
#   + 62 photos complémentaires T_IMG_*.jpg
IMAGES = RACINE / "Images"
DOSSIERS_IMAGES = [IMAGES]

# Préfixe des photos complémentaires : sert à renseigner la colonne « origine » du manifeste
PREFIXE_COMPLEMENTAIRE = "T_"

DATASET = RACINE / "dataset"
DATA_YAML = DATASET / "data.yaml"
RUNS = RACINE / "runs"
RESULTATS = RACINE / "resultats"
FIGURES = RESULTATS / "figures"
TABLEAUX = RESULTATS / "tableaux"
VERIFICATION = RESULTATS / "verification"

# ---------------------------------------------------------------------------
# Classes et points clés
# ---------------------------------------------------------------------------
CLASSES = [
    "seringue_10",          # 0
    "seringue_20",          # 1
    "seringue_60",          # 2
    "liquide_marron",       # 3
    "liquide_orange",       # 4
    "liquide_transparent",  # 5
]
CLASSES_SERINGUE = {0: 10.0, 1: 20.0, 2: 60.0}   # id -> capacité en ml
CLASSES_LIQUIDE = {3: "marron", 4: "orange", 5: "transparent"}

# Ordre des points clés (IMPORTANT : identique à l'annotation)
POINTS_CLES = ["grad_0", "grad_max", "niveau"]
NB_POINTS = len(POINTS_CLES)

# Noms acceptés dans CVAT -> nom officiel (pour tolérer les variantes)
ALIAS_CLASSES = {
    "seringue_10ml": "seringue_10", "seringue10": "seringue_10",
    "seringue_20ml": "seringue_20", "seringue20": "seringue_20",
    "seringue_60ml": "seringue_60", "seringue60": "seringue_60",
    "marron": "liquide_marron", "orange": "liquide_orange",
    "transparent": "liquide_transparent",
}
ALIAS_POINTS = {
    "grad0": "grad_0", "graduation_0": "grad_0", "zero": "grad_0", "0": "grad_0",
    "gradmax": "grad_max", "graduation_max": "grad_max", "max": "grad_max",
    "niv": "niveau", "level": "niveau", "niveau_liquide": "niveau",
}
# Étiquette CVAT de type "Points" contenant les 3 points (si pas de squelette)
LABELS_POINTS_VOLUME = {"points_volume"}
# Ordre dans lequel les 3 points de « points_volume » ont été CLIQUÉS dans CVAT.
# Vérifié sur l'export du 24/11 : cohérent sur 275/275 images (erreur volume moy. 0,8 ml).
ORDRE_POINTS_VOLUME = ["grad_0", "niveau", "grad_max"]

# Contrôle : les points clés d'une seringue doivent être dans son rectangle (avertissement sinon)
MARGE_BOITE = 0.02    # tolérance (fraction de l'image) pour juger qu'un point est dans la boîte

# ---------------------------------------------------------------------------
# Préparation du dataset
# ---------------------------------------------------------------------------
TAILLE_MAX = 1280                 # côté le plus long après redimensionnement (px)
QUALITE_JPEG = 95
PROPORTIONS = (0.70, 0.15, 0.15)  # train / val / test (dans chaque séquence)
ECART_MAX_SEQUENCE = 20           # écart de numéro au-delà duquel une nouvelle séquence commence
SUR_ECHANTILLONNAGE = {"seringue_10": 3}   # images d'entraînement dupliquées (x3)

# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
# 3 générations de YOLO, même taille (nano) : v8 (2023), 11 (2024), 26 (2025)
MODELES = ["yolov8n-pose.pt", "yolo11n-pose.pt", "yolo26n-pose.pt"]
MODELE_REFERENCE = "yolo11n-pose.pt"

# Augmentation adaptée au problème (D) : géométrie sans rotation / shear /
# perspective / flip vertical (ils déformaient l'axe grad_0 -> grad_max),
# teinte et saturation réduites car la COULEUR du liquide est une classe à prédire.
AUGMENTATION_ADAPTEE = dict(
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10, mixup=0.0,
    hsv_h=0.005, hsv_s=0.3, hsv_v=0.4,
)
# Augmentation par défaut d'Ultralytics (B)
AUGMENTATION_DEFAUT = dict(
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10, mixup=0.0,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
)
# Aucune augmentation (A)
AUGMENTATION_AUCUNE = dict(
    degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
    fliplr=0.0, flipud=0.0, mosaic=0.0, close_mosaic=0, mixup=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
)
AUGMENTATIONS = {"A_aucune": AUGMENTATION_AUCUNE,
                 "B_defaut": AUGMENTATION_DEFAUT,
                 "D_adaptee": AUGMENTATION_ADAPTEE}

# Configuration expérimentale de référence (chapitre V.3) = configuration de fusion_D
CONFIG_REFERENCE = dict(
    epochs=200, imgsz=640, batch=16, lr0=0.01, optimizer="SGD",
    patience=50, pose=24.0, seed=0, deterministic=True,
    workers=2,   # 4 faisait planter le chargement des données sous Windows (validation)
    **AUGMENTATION_ADAPTEE,
)

# Études d'hyperparamètres (chapitre VI) : un seul paramètre varie à la fois
ETUDES = {
    "epochs": [50, 100, 200],
    "batch": [8, 16, 32],
    "imgsz": [480, 640, 960],
    "lr0": [0.001, 0.01, 0.05],
    "augmentation": list(AUGMENTATIONS),
}

# Prédiction
CONFIANCE = 0.25
CONTENANCE_MIN = 0.5   # part minimale de la boîte liquide incluse dans la seringue


def ecrire_data_yaml(dossier=DATASET):
    """(Ré)écrit data.yaml avec un chemin ABSOLU.

    Ultralytics interprète un chemin relatif par rapport à son propre dossier
    'datasets', d'où le chemin absolu. On le réécrit avant chaque entraînement
    pour que le projet fonctionne aussi après un déplacement (ex. Colab).
    """
    dossier = Path(dossier)
    lignes = [
        f"path: {dossier.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"kpt_shape: [{NB_POINTS}, 3]   # {', '.join(POINTS_CLES)} ; (x, y, visibilité)",
        f"flip_idx: {list(range(NB_POINTS))}   # aucun point ne s'échange au retournement",
        "",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    (dossier / "data.yaml").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return dossier / "data.yaml"
