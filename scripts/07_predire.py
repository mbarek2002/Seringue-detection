"""07 - Détection et identification sur de nouvelles images (chapitre IX).

Pour chaque seringue détectée : type (10/20/60 ml), couleur du liquide, volume.

Usage : python scripts/07_predire.py --poids <best.pt> [--source dataset/images/test] [--conf 0.25]
        (--source : une image ou un dossier ; par défaut, les images du jeu de test)
Sorties : resultats/predictions/<image>.jpg  (image annotée)
          resultats/predictions/predictions.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import CONFIANCE, DATASET, RESULTATS  # noqa: E402
from outils import EXTENSIONS_IMAGES, dessiner, objets_depuis_prediction, ouvrir_image  # noqa: E402
from volume import interpreter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", required=True)
    ap.add_argument("--source", default=str(DATASET / "images" / "test"),
                    help="image ou dossier d'images (défaut : les images du jeu de test)")
    ap.add_argument("--conf", type=float, default=CONFIANCE)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sortie", default=str(RESULTATS / "predictions"))
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.poids)
    src = Path(args.source)
    images = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTENSIONS_IMAGES)
    if not images:
        sys.exit(f"Aucune image dans {src}")
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    dev = {"device": args.device} if args.device is not None else {}

    lignes = []
    for chemin in images:
        im = ouvrir_image(chemin)
        W, H = im.size
        r = model.predict(im, conf=args.conf, imgsz=args.imgsz, verbose=False, **dev)[0]
        objets = objets_depuis_prediction(r)
        resultats = interpreter(objets, W, H)
        textes = {}
        for res in resultats:
            textes[objets.index(res.seringue)] = res.texte()
            lignes.append(dict(image=chemin.name, type=res.seringue.nom, capacite_ml=res.capacite,
                               couleur=res.couleur,
                               volume_ml=None if res.volume is None else round(res.volume, 1),
                               confiance=round(res.seringue.confiance, 3),
                               inference_ms=round(r.speed.get("inference", 0), 1)))
        if not resultats:
            lignes.append(dict(image=chemin.name, type="aucune seringue détectée"))
        dessiner(im, objets, textes).save(sortie / f"{chemin.stem}.jpg", quality=90)
        print(f"{chemin.name:35s} " + (" || ".join(x.texte() for x in resultats) or "aucune seringue"))

    pd.DataFrame(lignes).to_csv(sortie / "predictions.csv", index=False)
    print(f"\nImages annotées et predictions.csv : {sortie}")


if __name__ == "__main__":
    main()
