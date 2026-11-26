"""06 - Évaluation détaillée du modèle retenu (chapitre VII).

Partie 1 - métriques Ultralytics sur le jeu de test (VII.1 à VII.6) :
    Precision, Recall, F1, mAP@50, mAP@50-95 (boîtes et points clés), par classe,
    + courbes P, R, F1, PR et matrices de confusion (brute et normalisée)
    -> runs/evaluation/<nom>/  et  resultats/tableaux/eval_par_classe.csv

Partie 2 - évaluation « métier », image par image :
    - IoU entre seringue prédite et réelle (VII.4.1)
    - type de seringue correct ? couleur correcte ? (VII.6, IX.5.4, IX.5.5)
    - erreur de volume en ml (volume prédit vs volume des points annotés)
    - faux positifs / faux négatifs (IX.5.2, IX.5.3)
    -> resultats/tableaux/eval_par_image.csv, eval_resume.csv,
       eval_confusion_type.csv, eval_confusion_couleur.csv
    -> resultats/figures/eval_reel_vs_predit/  (vert = réel, rouge = prédit ; VII.4.2)

Usage : python scripts/06_evaluer.py --poids runs/hyperparametres/reference/weights/best.pt
        (sans --poids : meilleur modèle de resultats/tableaux/comparaison_modeles.csv)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "commun"))
import yaml  # noqa: E402

from config import CLASSES, CONFIANCE, DATA_YAML, DATASET, RESULTATS, RUNS, TABLEAUX, ecrire_data_yaml  # noqa: E402
from outils import dessiner, iou, lire_labels, objets_depuis_prediction, ouvrir_image  # noqa: E402
from volume import interpreter  # noqa: E402


def choisir_poids(poids):
    if poids:
        return Path(poids)
    tab = TABLEAUX / "comparaison_modeles.csv"
    if tab.exists():
        df = pd.read_csv(tab).sort_values("pose_mAP50-95", ascending=False)
        return Path(df.iloc[0]["poids"])
    sys.exit("Préciser --poids (aucun tableau comparaison_modeles.csv trouvé).")


def metriques_par_classe(m):
    lignes = []
    idx = list(getattr(m.box, "ap_class_index", []))
    for j, c in enumerate(idx):
        p, r = float(m.box.p[j]), float(m.box.r[j])
        lignes.append(dict(classe=CLASSES[int(c)], precision=round(p, 4), rappel=round(r, 4),
                           f1=round(2 * p * r / (p + r), 4) if p + r else 0.0,
                           mAP50=round(float(m.box.ap50[j]), 4), mAP50_95=round(float(m.box.ap[j]), 4)))
    return pd.DataFrame(lignes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=CONFIANCE)
    ap.add_argument("--imgsz", type=int, default=None, help="défaut : celle de l'entraînement (args.yaml)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--nb-images", type=int, default=30, help="nombre d'images réel/prédit à dessiner")
    ap.add_argument("--dataset", default=str(DATASET),
                    help="dossier du jeu évalué (défaut : dataset/ ; ex. dataset_externe pour le test externe)")
    ap.add_argument("--suffixe", default=None,
                    help="suffixe du dossier de sortie (défaut : le split, ou « externe » si --dataset ≠ dataset/)")
    args = ap.parse_args()

    from ultralytics import YOLO
    poids = choisir_poids(args.poids)
    jeu = Path(args.dataset).resolve()
    externe = jeu != DATASET.resolve()
    nom = f"{poids.parent.parent.name}_{args.suffixe or ('externe' if externe else args.split)}"
    if args.imgsz is None:
        cfg = poids.parent.parent / "args.yaml"
        args.imgsz = int(yaml.safe_load(cfg.read_text())["imgsz"]) if cfg.exists() else 640
    out = RESULTATS / "evaluation" / nom
    out.mkdir(parents=True, exist_ok=True)
    print(f"Modèle : {poids}\nJeu : {jeu} ({args.split}) | imgsz : {args.imgsz}\nSorties : {out}")
    data_yaml = ecrire_data_yaml(jeu)
    model = YOLO(str(poids))
    dev = {"device": args.device} if args.device is not None else {}

    # ---------------- Partie 1 : métriques Ultralytics ----------------
    m = model.val(data=str(data_yaml), split=args.split, imgsz=args.imgsz, plots=True,
                  project=str(RUNS / "evaluation"), name=nom, exist_ok=True, **dev)
    pc = metriques_par_classe(m)
    pc.to_csv(out / "eval_par_classe.csv", index=False)
    print("\n=== Métriques par classe (boîtes) ===")
    print(pc.to_string(index=False))

    # ---------------- Partie 2 : évaluation métier ----------------
    sortie_img = out / "reel_vs_predit"
    sortie_img.mkdir(parents=True, exist_ok=True)
    lignes = []
    images = sorted((jeu / "images" / args.split).glob("*.jpg"))
    images = [p for p in images if "_dup" not in p.stem]
    for n, chemin in enumerate(images):
        im = ouvrir_image(chemin)
        W, H = im.size
        reel = lire_labels(jeu / "labels" / args.split / f"{chemin.stem}.txt")
        r = model.predict(im, conf=args.conf, imgsz=args.imgsz, verbose=False, **dev)[0]
        pred = objets_depuis_prediction(r)
        res_reel, res_pred = interpreter(reel, W, H), interpreter(pred, W, H)

        # appariement des seringues par IoU décroissant
        paires = sorted(((iou(a.seringue.xyxy, b.seringue.xyxy), i, j)
                         for i, a in enumerate(res_reel) for j, b in enumerate(res_pred)), reverse=True)
        pris_r, pris_p = set(), set()
        for v, i, j in paires:
            if v < 0.5 or i in pris_r or j in pris_p:
                continue
            pris_r.add(i)
            pris_p.add(j)
            a, b = res_reel[i], res_pred[j]
            lignes.append(dict(
                image=chemin.stem, statut="détectée", iou=round(v, 3),
                type_reel=a.seringue.nom, type_predit=b.seringue.nom,
                couleur_reelle=a.couleur, couleur_predite=b.couleur,
                volume_reel=None if a.volume is None else round(a.volume, 2),
                volume_predit=None if b.volume is None else round(b.volume, 2),
                erreur_volume=None if a.volume is None or b.volume is None else round(abs(a.volume - b.volume), 2),
                confiance=round(b.seringue.confiance, 3)))
        for i, a in enumerate(res_reel):
            if i not in pris_r:
                lignes.append(dict(image=chemin.stem, statut="faux négatif", type_reel=a.seringue.nom,
                                   couleur_reelle=a.couleur))
        for j, b in enumerate(res_pred):
            if j not in pris_p:
                lignes.append(dict(image=chemin.stem, statut="faux positif", type_predit=b.seringue.nom,
                                   couleur_predite=b.couleur, confiance=round(b.seringue.confiance, 3)))

        if n < args.nb_images:
            img = dessiner(im, reel, couleur_fixe=(0, 200, 0))
            img = dessiner(img, pred, {i: next((x.texte() for x in res_pred if x.seringue is o), o.nom)
                                       for i, o in enumerate(pred)}, couleur_fixe=(230, 0, 0))
            img.save(sortie_img / f"{chemin.stem}.jpg", quality=85)

    df = pd.DataFrame(lignes)
    df.to_csv(out / "eval_par_image.csv", index=False)
    det = df[df.statut == "détectée"]
    resume = {
        "images": len(images),
        "seringues_reelles": int((df.statut != "faux positif").sum()),
        "detectees": len(det),
        "faux_negatifs": int((df.statut == "faux négatif").sum()),
        "faux_positifs": int((df.statut == "faux positif").sum()),
        "iou_moyen": round(det.iou.mean(), 3) if len(det) else np.nan,
        "exactitude_type_%": round((det.type_reel == det.type_predit).mean() * 100, 1) if len(det) else np.nan,
        "exactitude_couleur_%": round((det.couleur_reelle == det.couleur_predite).mean() * 100, 1) if len(det) else np.nan,
        "erreur_volume_moy_ml": round(det.erreur_volume.mean(), 2) if len(det) else np.nan,
        "erreur_volume_mediane_ml": round(det.erreur_volume.median(), 2) if len(det) else np.nan,
    }
    # Erreur de volume sur les seringues qui contiennent vraiment du liquide (sans les vides)
    liq = det[det.couleur_reelle != "vide"] if len(det) else det
    resume["seringues_avec_liquide"] = len(liq)
    resume["erreur_volume_moy_ml_avec_liquide"] = round(liq.erreur_volume.mean(), 2) if len(liq) else np.nan
    resume["erreur_volume_mediane_ml_avec_liquide"] = round(liq.erreur_volume.median(), 2) if len(liq) else np.nan
    for t, g in det.groupby("type_reel"):
        resume[f"erreur_volume_moy_ml_{t}"] = round(g.erreur_volume.mean(), 2)
    pd.Series(resume).to_csv(out / "eval_resume.csv", header=["valeur"])
    if len(det):
        pd.crosstab(det.type_reel, det.type_predit).to_csv(out / "eval_confusion_type.csv")
        pd.crosstab(det.couleur_reelle, det.couleur_predite).to_csv(out / "eval_confusion_couleur.csv")

    print("\n=== Évaluation métier ===")
    for k, v in resume.items():
        print(f"  {k:28s} {v}")
    if len(det):
        print("\nConfusion type (lignes = réel) :\n", pd.crosstab(det.type_reel, det.type_predit))
        print("\nConfusion couleur (lignes = réel) :\n", pd.crosstab(det.couleur_reelle, det.couleur_predite))
    print(f"\nCourbes et matrices de confusion Ultralytics : {RUNS / 'evaluation' / nom}")
    print(f"Images réel (vert) / prédit (rouge) : {sortie_img}")


if __name__ == "__main__":
    main()
