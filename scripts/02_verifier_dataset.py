"""02 - Vérification de la cohérence images / annotations (chapitre IV.4).

Contrôles effectués sur dataset/ :
  - chaque image a son fichier label (et inversement)
  - format : classe + 4 valeurs de boîte + 3 x (x, y, v) ; valeurs dans [0, 1]
  - chaque image contient au moins une seringue, avec ses 3 points clés visibles
  - les liquides n'ont pas de points clés
  - le niveau est ENTRE grad_0 et grad_max et proche de l'axe
  - le liquide est du côté de grad_0 (sinon grad_0 et grad_max sont probablement inversés)
  - chaque liquide est contenu dans une seringue
Sorties :
  resultats/verification/problemes.csv
  resultats/verification/<split>/<image>.jpg  (images avec boîtes et points dessinés)

Usage : python scripts/02_verifier_dataset.py [--toutes]   (--toutes : dessine toutes les images,
        sinon seulement celles qui posent problème + 3 exemples par séquence)
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import CLASSES, DATASET, VERIFICATION  # noqa: E402
from outils import contenance, dessiner, legende_points, lire_labels, ouvrir_image  # noqa: E402
from volume import calculer_volume, position_niveau  # noqa: E402

SPLITS = ("train", "val", "test")


def verifier_image(objets, W, H):
    pb = []
    seringues = [o for o in objets if o.est_seringue]
    liquides = [o for o in objets if o.est_liquide]
    if not seringues:
        pb.append("aucune seringue")
    for o in objets:
        if not (0 <= o.classe < len(CLASSES)):
            pb.append(f"classe inconnue {o.classe}")
        vals = np.r_[o.boite, o.points[:, :2].ravel()]
        if (vals < 0).any() or (vals > 1).any():
            pb.append(f"{o.nom} : coordonnées hors [0,1]")
        if o.boite[2] <= 0 or o.boite[3] <= 0:
            pb.append(f"{o.nom} : boîte de taille nulle")
    for o in liquides:
        if (o.points[:, 2] > 0).any():
            pb.append(f"{o.nom} : un liquide ne doit pas avoir de points clés")
        if not any(contenance(o.xyxy, s.xyxy) >= 0.5 for s in seringues):
            pb.append(f"{o.nom} : liquide en dehors de toute seringue")
    for s in seringues:
        nv = int((s.points[:, 2] > 0).sum())
        if nv < 3:
            pb.append(f"{s.nom} : {nv}/3 points clés visibles")
            continue
        t, ecart = position_niveau(s.points, W, H)
        if t is None:
            pb.append(f"{s.nom} : grad_0 et grad_max confondus")
            continue
        if t < -0.05 or t > 1.05:
            pb.append(f"{s.nom} : niveau hors de [grad_0, grad_max] (t={t:.2f})")
        if ecart > 0.15:
            pb.append(f"{s.nom} : niveau loin de l'axe de la seringue (écart={ecart:.2f})")
        # le liquide doit être entre grad_0 et le niveau
        for l in liquides:
            if contenance(l.xyxy, s.xyxy) < 0.5 or t < 0.15:
                continue
            g0, gm = s.points[0, :2] * [W, H], s.points[1, :2] * [W, H]
            c = np.array([l.boite[0] * W, l.boite[1] * H])
            axe = gm - g0
            tc = float((c - g0) @ axe / (axe @ axe))
            if tc > t + 0.1:
                pb.append(f"{s.nom} : liquide du côté de grad_max -> grad_0 et grad_max inversés ?")
    return pb


def main():
    global VERIFICATION
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--toutes", action="store_true", help="dessiner toutes les images")
    ap.add_argument("--sortie", default=str(VERIFICATION))
    args = ap.parse_args()
    ds = Path(args.dataset)
    VERIFICATION = Path(args.sortie)

    lignes, stats = [], Counter()
    exemples_par_sequence = Counter()
    sequences = {}
    if (ds / "manifest.csv").exists():
        with open(ds / "manifest.csv", encoding="utf-8") as f:
            sequences = {r["image"]: r["sequence"] for r in csv.DictReader(f)}
    for split in SPLITS:
        imgs = {p.stem: p for p in (ds / "images" / split).glob("*.jpg")}
        lbls = {p.stem: p for p in (ds / "labels" / split).glob("*.txt")}
        for s in sorted(set(lbls) - set(imgs)):
            lignes.append((split, s, "label sans image"))
        (VERIFICATION / split).mkdir(parents=True, exist_ok=True)
        for stem, chemin in sorted(imgs.items()):
            if "_dup" in stem:
                continue
            stats["images"] += 1
            if stem not in lbls:
                lignes.append((split, stem, "image sans label"))
                continue
            try:
                objets = lire_labels(lbls[stem])
            except ValueError as e:
                lignes.append((split, stem, str(e)))
                continue
            im = ouvrir_image(chemin)
            W, H = im.size
            pb = verifier_image(objets, W, H)
            lignes += [(split, stem, p) for p in pb]
            stats["images avec problème"] += bool(pb)
            for o in objets:
                stats[o.nom] += 1
            seq = sequences.get(stem, stem.rstrip("0123456789"))
            if args.toutes or pb or exemples_par_sequence[seq] < 3:
                exemples_par_sequence[seq] += 1
                textes = {}
                for i, o in enumerate(objets):
                    if o.est_seringue:
                        v = calculer_volume(o.classe, o.points, W, H)
                        textes[i] = f"{o.nom} | {v:.1f} ml" if v is not None else o.nom
                dessiner(im, objets, textes).save(VERIFICATION / split / f"{'PB_' if pb else ''}{stem}.jpg",
                                                  quality=85)

    with open(VERIFICATION / "problemes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "probleme"])
        w.writerows(lignes)

    print(f"Images vérifiées : {stats['images']}  |  avec problème : {stats['images avec problème']}")
    print("Objets :", {c: stats[c] for c in CLASSES})
    types = Counter(p.split(":")[-1].split("(")[0].strip() for _, _, p in lignes)
    for t, n in types.most_common():
        print(f"  {n:4d} x {t}")
    print(f"\nDétail : {VERIFICATION / 'problemes.csv'}")
    print(f"Images dessinées : {VERIFICATION}  (PB_* = à corriger ; points : {legende_points()})")
    print("Étape suivante : python scripts/03_statistiques.py")


if __name__ == "__main__":
    main()
