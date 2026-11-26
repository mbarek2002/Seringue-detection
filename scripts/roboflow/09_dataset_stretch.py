"""09 - Copie du dataset avec images ÉTIRÉES en 640x640 (« Stretch » de Roboflow).

Sert à reproduire les versions Roboflow V1 / V2 (redimensionnement « Stretch 640x640 »).
Ultralytics fait par défaut un « Fit » (letterbox : réduction sans déformation + bandes).

Les labels YOLO sont en coordonnées RELATIVES (0-1) : un étirement ne les change pas,
ils sont donc copiés tels quels. train / val / test (et les _dup du sur-échantillonnage)
gardent exactement le même découpage que dataset/.

Entrée  : dataset/            (généré par le script 01)
Sortie  : dataset_stretch/    images 640x640 + labels + data.yaml + manifest.csv

Usage : python scripts/roboflow/09_dataset_stretch.py [--taille 640]
"""
import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commun"))
from config import DATASET, QUALITE_JPEG, RACINE, ecrire_data_yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(DATASET))
    ap.add_argument("--sortie", default=str(RACINE / "dataset_stretch"))
    ap.add_argument("--taille", type=int, default=640)
    args = ap.parse_args()

    src, dst, t = Path(args.source), Path(args.sortie), args.taille
    if not (src / "images").exists():
        sys.exit(f"{src / 'images'} introuvable : lancer d'abord scripts/01_preparer_dataset.py")
    for d in ("images", "labels"):
        if (dst / d).exists():
            shutil.rmtree(dst / d)

    total = 0
    for split in ("train", "val", "test"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        images = sorted((src / "images" / split).glob("*.jpg"))
        for p in images:
            with Image.open(p) as im:
                im.convert("RGB").resize((t, t), Image.BILINEAR).save(
                    dst / "images" / split / p.name, "JPEG", quality=QUALITE_JPEG)
            lbl = src / "labels" / split / f"{p.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, dst / "labels" / split / lbl.name)
        print(f"  {split:5s} : {len(images)} images -> {t}x{t}")
        total += len(images)
    for f in ("manifest.csv", "avertissements.csv"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    ecrire_data_yaml(dst)
    print(f"\n{total} images étirées en {t}x{t} -> {dst}")
    print(f"data.yaml : {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
