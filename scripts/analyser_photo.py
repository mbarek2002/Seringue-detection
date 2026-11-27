"""Analyse d'une photo avec le modèle final.

Pour chaque seringue détectée : type, couleur du liquide, boîte englobante,
3 points clés (grad_0, grad_max, niveau) et volume.

Usage : python scripts/analyser_photo.py chemin/vers/photo.jpg
        [--poids modele_final/best.pt] [--conf 0.25] [--device cpu]
Sorties : resultats/analyse/<photo>.jpg   image annotée
          resultats/analyse/<photo>.json  résultats détaillés
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import CONFIANCE, POINTS_CLES, RACINE, RESULTATS  # noqa: E402
from outils import dessiner, objets_depuis_prediction, ouvrir_image  # noqa: E402
from volume import interpreter, position_niveau  # noqa: E402


def boite_pixels(objet, W, H):
    x1, y1, x2, y2 = objet.xyxy
    return [round(x1 * W), round(y1 * H), round(x2 * W), round(y2 * H)]


def points_pixels(objet, W, H):
    return {nom: ({"x": round(x * W), "y": round(y * H)} if v > 0 else None)
            for nom, (x, y, v) in zip(POINTS_CLES, objet.points)}


def main():
    ap = argparse.ArgumentParser(description="Détecte les seringues d'une photo et estime leur volume.")
    ap.add_argument("photo")
    ap.add_argument("--poids", default=str(RACINE / "modele_final" / "best.pt"))
    ap.add_argument("--conf", type=float, default=CONFIANCE)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sortie", default=str(RESULTATS / "analyse"))
    args = ap.parse_args()

    photo = Path(args.photo)
    if not photo.is_file():
        sys.exit(f"Photo introuvable : {photo}")

    from ultralytics import YOLO
    model = YOLO(args.poids)
    im = ouvrir_image(photo)
    W, H = im.size
    dev = {"device": args.device} if args.device is not None else {}
    r = model.predict(im, conf=args.conf, imgsz=args.imgsz, verbose=False, **dev)[0]
    objets = objets_depuis_prediction(r)
    resultats = interpreter(objets, W, H)

    seringues = []
    textes = {}
    for n, res in enumerate(resultats, 1):
        s = res.seringue
        t, _ = position_niveau(s.points, W, H)
        textes[objets.index(s)] = res.texte()
        seringues.append({
            "numero": n,
            "type": s.nom,
            "capacite_ml": res.capacite,
            "confiance": round(s.confiance, 3),
            "boite": boite_pixels(s, W, H),
            "points": points_pixels(s, W, H),
            "position_niveau": None if t is None else round(t, 3),
            "volume_ml": None if res.volume is None else round(res.volume, 1),
            "couleur": res.couleur,
            "liquide": None if res.liquide is None else {
                "classe": res.liquide.nom,
                "confiance": round(res.liquide.confiance, 3),
                "boite": boite_pixels(res.liquide, W, H),
            },
        })

    print(f"\nPhoto : {photo.name}  ({W} x {H} px)")
    print(f"Seringues détectées : {len(seringues)}")
    for s in seringues:
        print(f"\n  Seringue {s['numero']} : {s['type']} (confiance {s['confiance']:.2f})")
        print(f"    Boîte (x1, y1, x2, y2) : {s['boite']}")
        for nom, p in s["points"].items():
            print(f"    {nom:9s}: " + (f"({p['x']}, {p['y']})" if p else "non visible"))
        print(f"    Couleur du liquide : {s['couleur']}")
        if s["liquide"]:
            print(f"    Boîte du liquide   : {s['liquide']['boite']}")
        vol = f"{s['volume_ml']:.1f} ml / {s['capacite_ml']:g} ml" if s["volume_ml"] is not None else "non calculable"
        print(f"    Volume : {vol}")

    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    dessiner(im, objets, textes).save(sortie / f"{photo.stem}.jpg", quality=90)
    with open(sortie / f"{photo.stem}.json", "w", encoding="utf-8") as f:
        json.dump({"photo": photo.name, "largeur": W, "hauteur": H, "seringues": seringues},
                  f, ensure_ascii=False, indent=2)
    print(f"\nImage annotée et résultats JSON : {sortie}")


if __name__ == "__main__":
    main()
