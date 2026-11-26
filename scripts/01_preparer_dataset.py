"""01 - Préparation du dataset YOLO-pose (chapitre IV).

Entrée  : data annotated/annotation.xml (config.ANNOTATIONS_XML), export « CVAT for images 1.1 »,
          SEULE source des annotations : 337 images
            base initiale          : 275 images IMG_* / frame*
            photos complémentaires : 62 photos T_IMG_*
          Images d'origine : dossier Images/ (config.IMAGES).
Sortie  : dataset/images/{train,val,test}, dataset/labels/{train,val,test}, dataset/data.yaml,
          dataset/manifest.csv (colonne « origine »), resultats/tableaux/equilibre_split.csv

Étapes :
  1. lecture et FUSION des annotations CVAT (squelettes, points, polygones, rectangles ; les
     rectangles tournés sont convertis en rectangle droit englobant)
  2. association des 3 points clés (grad_0, grad_max, niveau) à leur seringue
  3. redressement EXIF + redimensionnement des images (TAILLE_MAX)
  4. découpage train/val/test STRATIFIÉ : par blocs à l'intérieur de chaque séquence
     (même prise de vue + même type + même couleur) -> chaque combinaison type x couleur
     est présente dans les 3 jeux, dans les mêmes proportions
  5. sur-échantillonnage des classes rares dans train
  6. écriture du data.yaml (chemin absolu) + tableau d'équilibre du découpage

Les annotations de la seringue peuvent être faites de 3 façons dans CVAT :
  a) squelette nommé seringue_XX avec les points grad_0 / grad_max / niveau
  b) polygone ou rectangle seringue_XX  +  squelette (nom libre) avec les 3 points
  c) polygone ou rectangle seringue_XX  +  étiquette Points « points_volume »
     (3 points cliqués DANS L'ORDRE grad_0, grad_max, niveau)

Usage : python scripts/01_preparer_dataset.py [--xml chemin] [--garder-vides]
        (--xml : autre export CVAT que data annotated/annotation.xml)
"""
import argparse
import csv
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import (ALIAS_CLASSES, ALIAS_POINTS, ANNOTATIONS_XML, CLASSES, CLASSES_SERINGUE,  # noqa: E402
                    CVAT_EXPORT, DATASET, DOSSIERS_IMAGES, ECART_MAX_SEQUENCE, LABELS_POINTS_VOLUME,
                    MARGE_BOITE, NB_POINTS, ORDRE_POINTS_VOLUME, POINTS_CLES, PREFIXE_COMPLEMENTAIRE,
                    PROPORTIONS, QUALITE_JPEG, SUR_ECHANTILLONNAGE, TABLEAUX, TAILLE_MAX,
                    ecrire_data_yaml)
from outils import Objet, boite_depuis_points, ecrire_labels, ouvrir_image, redimensionner, trouver_image  # noqa: E402

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# 1. Lecture du XML CVAT
# ---------------------------------------------------------------------------
def nom_classe(label):
    n = label.strip().lower().replace(" ", "_").replace("-", "_")
    n = ALIAS_CLASSES.get(n, n)
    return CLASSES.index(n) if n in CLASSES else None


def nom_point(label):
    n = label.strip().lower().replace(" ", "_").replace("-", "_")
    n = ALIAS_POINTS.get(n, n)
    return n if n in POINTS_CLES else None


def visibilite(el):
    if el.get("outside", "0") == "1":
        return 0
    return 1 if el.get("occluded", "0") == "1" else 2


def coords(el):
    """Liste de (x, y) en pixels pour polygon/polyline/points/box.

    Rectangle CVAT tourné : le XML donne le rectangle AVANT rotation (xtl, ytl, xbr, ybr)
    et l'angle à part (attribut `rotation`, en degrés, autour du centre). On renvoie
    alors les 4 coins tournés ; boite_depuis_points() en tire le rectangle droit
    englobant, seul format accepté par YOLO.
    """
    if el.tag == "box":
        x0, y0, x1, y1 = (float(el.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
        coins = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        angle = float(el.get("rotation", 0) or 0)
        if angle:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            coins = [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in coins]
        return coins
    return [tuple(map(float, p.split(","))) for p in el.get("points", "").split(";") if p]


def trouver_xml(chemin=None):
    if chemin:
        return Path(chemin)
    candidats = sorted(CVAT_EXPORT.glob("*.xml")) + sorted(CVAT_EXPORT.glob("*.zip"))
    if not candidats:
        sys.exit(f"Aucun export trouvé dans {CVAT_EXPORT}\n"
                 "-> Dans CVAT : Export dataset > « CVAT for images 1.1 » (sans les images), "
                 "puis déposer le .zip dans ce dossier.")
    return candidats[-1]


def charger_xml(chemin):
    chemin = Path(chemin)
    if chemin.suffix.lower() == ".zip":
        with zipfile.ZipFile(chemin) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".xml")]
            if not noms:
                sys.exit(f"Pas de fichier .xml dans {chemin.name} : l'export n'est pas au format "
                         "« CVAT for images 1.1 ».")
            return ET.fromstring(z.read(noms[0]))
    return ET.parse(chemin).getroot()


def boite_estimee(pc, W, H, marge_axe=0.20, demi_largeur=0.12):
    """Rectangle autour de l'axe grad_0 -> grad_max (en pixels), prolongé de `marge_axe` aux deux
    bouts et élargi de `demi_largeur` x longueur de chaque côté. Retourne 4 coins normalisés."""
    vis = pc[pc[:, 2] > 0, :2] * [W, H]
    if len(vis) < 2:
        return pc[:, :2]
    a, b = (pc[0, :2] * [W, H], pc[1, :2] * [W, H]) if (pc[:2, 2] > 0).all() else (vis[0], vis[-1])
    axe = b - a
    L = float(np.hypot(*axe)) or 1.0
    u = axe / L
    n = np.array([-u[1], u[0]])
    a, b = a - u * marge_axe * L, b + u * marge_axe * L
    coins = [a + n * demi_largeur * L, a - n * demi_largeur * L, b + n * demi_largeur * L, b - n * demi_largeur * L]
    return np.array(coins) / [W, H]


def lire_image_cvat(el):
    """Convertit un <image> CVAT en (objets, avertissements)."""
    W, H = float(el.get("width")), float(el.get("height"))
    norm = lambda pts: np.array([(x / W, y / H) for x, y in pts])  # noqa: E731
    seringues = []      # [cls, pts_norm, points_cles | None]
    groupes = []        # [points_cles (3,3), label_squelette_classe | None]
    points_isoles = {}  # nom_point -> (x, y, v)
    liquides = []
    avert = []

    for sh in el:
        label = sh.get("label", "")
        cls = nom_classe(label)
        if sh.tag == "skeleton":
            pc = np.zeros((NB_POINTS, 3))
            for p in sh.findall("points"):
                k = nom_point(p.get("label", ""))
                if k is None:
                    avert.append(f"point de squelette inconnu « {p.get('label')} »")
                    continue
                v = visibilite(p)
                if v > 0:
                    (x, y), = coords(p)
                    pc[POINTS_CLES.index(k)] = (x / W, y / H, v)
            groupes.append([pc, cls if cls in CLASSES_SERINGUE else None])
        elif sh.tag == "points" and label.strip().lower() in LABELS_POINTS_VOLUME:
            pts = coords(sh)
            if len(pts) != NB_POINTS:
                avert.append(f"points_volume avec {len(pts)} points au lieu de {NB_POINTS}")
                continue
            v = visibilite(sh)
            pc = np.zeros((NB_POINTS, 3))
            for nom_pt, (x, y) in zip(ORDRE_POINTS_VOLUME, pts):   # ordre de clic -> ordre YOLO
                pc[POINTS_CLES.index(nom_pt)] = (x / W, y / H, v)
            groupes.append([pc, None])
        elif sh.tag == "points" and nom_point(label):
            (x, y), *_ = coords(sh)
            points_isoles[nom_point(label)] = (x / W, y / H, visibilite(sh))
        elif sh.tag in ("polygon", "polyline", "box", "points") and cls is not None:
            pts = norm(coords(sh))
            if cls in CLASSES_SERINGUE:
                seringues.append([cls, pts, None])
            else:
                liquides.append(Objet(cls, boite_depuis_points(pts)))
        elif sh.tag in ("tag",):
            continue
        else:
            avert.append(f"forme ignorée : <{sh.tag}> « {label} »")

    if points_isoles:
        pc = np.zeros((NB_POINTS, 3))
        for k, val in points_isoles.items():
            pc[POINTS_CLES.index(k)] = val
        groupes.append([pc, None])

    # Association groupes de points -> seringues
    for pc, cls_sq in groupes:
        vis = pc[pc[:, 2] > 0, :2]
        if len(vis) == 0:
            avert.append("groupe de points clés vide")
            continue
        scores = []
        for i, s in enumerate(seringues):
            x0, y0 = s[1].min(0) - 0.03
            x1, y1 = s[1].max(0) + 0.03
            dedans = ((vis[:, 0] >= x0) & (vis[:, 0] <= x1) & (vis[:, 1] >= y0) & (vis[:, 1] <= y1)).mean()
            scores.append((dedans, s[2] is None, i))
        libres = [sc for sc in scores if sc[1]]
        if libres and max(libres)[0] > 0.5:
            seringues[max(libres)[2]][2] = pc
        elif libres:
            # aucun rectangle ne contient les points : seringue libre la plus proche
            # (signalé ensuite par controler_boites())
            c = vis.mean(0)
            i = min((float(np.hypot(*(seringues[k][1].mean(0) - c))), k) for _, _, k in libres)[1]
            seringues[i][2] = pc
        elif cls_sq is not None:
            # squelette nommé seringue_XX sans polygone : boîte estimée depuis les points
            seringues.append([cls_sq, boite_estimee(pc, W, H), pc])
            avert.append("boîte de seringue estimée à partir des points (pas de polygone/rectangle)")
        else:
            avert.append("points clés sans seringue correspondante")

    objets = []
    for cls, pts, pc in seringues:
        if pc is None:
            avert.append(f"{CLASSES[cls]} sans points clés")
            pc = np.zeros((NB_POINTS, 3))
        objets.append(Objet(cls, boite_depuis_points(pts), np.clip(pc, 0, None)))
        objets[-1].points[:, :2] = np.clip(objets[-1].points[:, :2], 0, 1)
    objets += liquides
    return objets, avert, (int(W), int(H))


def contient(xyxy, pts, marge=MARGE_BOITE):
    pts = np.asarray(pts)
    return bool(((pts >= np.array(xyxy[:2]) - marge) & (pts <= np.array(xyxy[2:]) + marge)).all())


def controler_boites(objets):
    """Contrôle simple (aucune modification) : les points clés d'une seringue doivent être
    dans son rectangle. Ne devrait jamais arriver depuis la prise en compte de la rotation."""
    messages = []
    for o in objets:
        if not o.est_seringue:
            continue
        vis = o.points[o.points[:, 2] > 0, :2]
        if len(vis) and not contient(o.xyxy, vis):
            messages.append("points clés hors du rectangle de la seringue -> à vérifier dans CVAT")
    return messages


# ---------------------------------------------------------------------------
# 2. Séquences et découpage
# ---------------------------------------------------------------------------
def cle_sequence(nom):
    """'frame60ML_0117_crop0' -> ('frame60ML_', 117) ; 'IMG_3161' -> ('IMG_', 3161)."""
    m = re.search(r"\d{3,}", nom)
    if not m:
        return nom, 0
    return nom[:m.start()], int(m.group())


def construire_sequences(entrees):
    """Regroupe les images consécutives de même préfixe et même contenu (type + couleur)."""
    def signature(objs):
        return (tuple(sorted({o.classe for o in objs if o.est_seringue})),
                tuple(sorted({o.classe for o in objs if o.est_liquide})))
    tri = sorted(entrees, key=lambda e: cle_sequence(e["nom"]))
    groupes, courant, prec = [], [], None
    for e in tri:
        pref, num = cle_sequence(e["nom"])
        sig = signature(e["objets"])
        if prec and (pref != prec[0] or sig != prec[2] or num - prec[1] > ECART_MAX_SEQUENCE):
            groupes.append(courant)
            courant = []
        courant.append(e)
        prec = (pref, num, sig)
    if courant:
        groupes.append(courant)
    return groupes


def decouper(groupes):
    """Dans chaque séquence : début -> train, milieu -> val, fin -> test."""
    _, p_val, p_test = PROPORTIONS
    for gi, g in enumerate(groupes):
        n = len(g)
        n_test = round(n * p_test)
        n_val = round(n * p_val)
        if n >= 5:
            n_test, n_val = max(1, n_test), max(1, n_val)
        else:
            n_test = n_val = 0
        n_train = n - n_val - n_test
        for i, e in enumerate(g):
            e["groupe"] = gi
            e["split"] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", help="chemin de l'export CVAT (.xml ou .zip)")
    ap.add_argument("--garder-vides", action="store_true", help="garder les images sans seringue (fond)")
    ap.add_argument("--sortie", default=str(DATASET))
    args = ap.parse_args()

    sortie = Path(args.sortie)
    xml = trouver_xml(args.xml) if args.xml else (ANNOTATIONS_XML if ANNOTATIONS_XML.exists() else trouver_xml())
    print(f"Export CVAT : {xml}\n    images : " + " + ".join(str(d) for d in DOSSIERS_IMAGES))

    entrees, avertissements = [], []
    vus = set()   # noms d'image déjà lus (détection des doublons)
    for el in charger_xml(xml).iter("image"):
        nom = Path(el.get("name")).stem
        if nom in vus:
            sys.exit(f"ERREUR : l'image « {nom} » apparaît deux fois dans {xml.name}.\n"
                     "-> renommer l'une des deux images (et son nom dans le XML).")
        vus.add(nom)
        # base initiale (IMG_*, frame*) ou photos complémentaires (T_IMG_*)
        origine = "nouveau" if nom.startswith(PREFIXE_COMPLEMENTAIRE) else "ancien"
        objets, avert, taille_cvat = lire_image_cvat(el)
        avert += controler_boites(objets)
        avertissements += [(nom, a) for a in avert]
        if not any(o.est_seringue for o in objets) and not args.garder_vides:
            avertissements.append((nom, "aucune seringue -> image ignorée"))
            continue
        entrees.append(dict(nom=nom, objets=objets, taille_cvat=taille_cvat, origine=origine))
    if not entrees:
        sys.exit("Aucune image annotée trouvée dans les exports.")

    # Découpage
    groupes = construire_sequences(entrees)
    decouper(groupes)

    # Nettoyage de la sortie (dossiers générés uniquement)
    for d in ("images", "labels"):
        if (sortie / d).exists():
            shutil.rmtree(sortie / d)
        for s in SPLITS:
            (sortie / d / s).mkdir(parents=True, exist_ok=True)

    manifeste = []
    manquantes = []
    for i, e in enumerate(entrees, 1):
        src = trouver_image(e["nom"], DOSSIERS_IMAGES)
        if src is None:
            manquantes.append(e["nom"])
            continue
        im = ouvrir_image(src)
        w0, h0 = im.size
        wc, hc = e["taille_cvat"]
        if abs(w0 / h0 - wc / hc) > 0.01:
            avertissements.append((e["nom"], f"proportions différentes : image {w0}x{h0} / CVAT {wc}x{hc} "
                                             "(rotation EXIF ?) -> annotations peut-être décalées"))
        im = redimensionner(im, TAILLE_MAX)
        copies = 1
        if e["split"] == "train":
            for o in e["objets"]:
                copies = max(copies, SUR_ECHANTILLONNAGE.get(o.nom, 1))
        for k in range(copies):
            nom = e["nom"] if k == 0 else f"{e['nom']}_dup{k}"
            im.save(sortie / "images" / e["split"] / f"{nom}.jpg", "JPEG", quality=QUALITE_JPEG)
            ecrire_labels(sortie / "labels" / e["split"] / f"{nom}.txt", e["objets"])
        manifeste.append(dict(
            image=e["nom"], origine=e["origine"], source=str(src), largeur_origine=w0, hauteur_origine=h0,
            largeur=im.size[0], hauteur=im.size[1], split=e["split"], sequence=e["groupe"],
            copies=copies,
            seringues=" ".join(o.nom for o in e["objets"] if o.est_seringue),
            liquides=" ".join(o.nom for o in e["objets"] if o.est_liquide),
            points_visibles=int(sum((o.points[:, 2] > 0).sum() for o in e["objets"] if o.est_seringue)),
        ))
        if i % 25 == 0:
            print(f"  {i}/{len(entrees)} images traitées")

    with open(sortie / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifeste[0]))
        w.writeheader()
        w.writerows(manifeste)
    with open(sortie / "avertissements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "avertissement"])
        w.writerows(avertissements)
    ecrire_data_yaml(sortie)

    # Résumé
    print("\n=== RÉSUMÉ ===")
    print(f"Images annotées : {len(entrees)}  |  séquences : {len(groupes)}")
    if manquantes:
        print(f"⚠ {len(manquantes)} images introuvables (ignorées) : {manquantes[:8]}{' ...' if len(manquantes) > 8 else ''}")
        print("  -> les placer dans le dossier Images/ (config.IMAGES)")
    print("  par origine : " + ", ".join(f"{o} {n}" for o, n in sorted(Counter(m["origine"] for m in manifeste).items())))
    par_split = Counter(m["split"] for m in manifeste)
    fichiers = {s: len(list((sortie / "images" / s).glob("*.jpg"))) for s in SPLITS}
    for s in SPLITS:
        print(f"  {s:5s} : {par_split[s]:4d} images uniques  ({fichiers[s]} fichiers avec duplications)")
    cpt = defaultdict(Counter)
    for e in entrees:
        if e["nom"] not in manquantes:
            for o in e["objets"]:
                cpt[o.nom][e["split"]] += 1
    print(f"\n  {'classe':22s} {'train':>6s} {'val':>6s} {'test':>6s}")
    for c in CLASSES:
        print(f"  {c:22s} {cpt[c]['train']:6d} {cpt[c]['val']:6d} {cpt[c]['test']:6d}")
    # Tableau d'équilibre : images UNIQUES par combinaison type x couleur et par jeu
    tab = Counter()
    for m in manifeste:
        cle = (m["seringues"], m["liquides"] or "vide")
        tab[cle + (m["split"],)] += 1
        tab[cle + (f"{m['split']}_{m['origine']}",)] += 1
    combos = sorted({k[:2] for k in tab})
    colonnes = list(SPLITS) + [f"{s}_{o}" for s in SPLITS for o in ("ancien", "nouveau")]
    TABLEAUX.mkdir(parents=True, exist_ok=True)
    with open(TABLEAUX / "equilibre_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seringue", "liquide", "total"] + colonnes + ["part_test_%"])
        for s, l in combos:
            n = [tab[(s, l, c)] for c in colonnes]
            total = sum(n[:3])
            w.writerow([s, l, total] + n + [round(100 * n[2] / total, 1)])
    print(f"\n  Équilibre du découpage (images uniques)")
    print(f"  {'seringue':12s} {'liquide':20s} {'train':>6s} {'val':>5s} {'test':>5s}   dont nouveau (tr/val/te)")
    for s, l in combos:
        print(f"  {s:12s} {l:20s} {tab[(s, l, 'train')]:6d} {tab[(s, l, 'val')]:5d} {tab[(s, l, 'test')]:5d}"
              f"   {tab[(s, l, 'train_nouveau')]}/{tab[(s, l, 'val_nouveau')]}/{tab[(s, l, 'test_nouveau')]}")
    print(f"  -> {TABLEAUX / 'equilibre_split.csv'}")

    sans_pts = sum(1 for a in avertissements if "sans points clés" in a[1])
    print(f"\nAvertissements : {len(avertissements)} (dont {sans_pts} seringues sans points clés)"
          f" -> {sortie / 'avertissements.csv'}")
    print(f"data.yaml : {sortie / 'data.yaml'}")
    print("Étape suivante : python scripts/02_verifier_dataset.py")


if __name__ == "__main__":
    main()
