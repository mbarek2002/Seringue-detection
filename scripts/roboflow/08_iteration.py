"""08 - Une itération d'ajustement des hyperparamètres : entraîner -> tester -> comparer.

Chaque itération part de la configuration de référence (config.CONFIG_REFERENCE)
et ne modifie QUE les hyperparamètres passés avec --param. Elle :
  1. entraîne le modèle                      -> runs/iterations/<nom>/
  2. l'évalue sur le jeu de TEST (script 06)  -> resultats/evaluation/<nom>_test/
  3. ajoute une ligne au tableau comparatif   -> resultats/tableaux/iterations.csv

Usage :
  python scripts/roboflow/08_iteration.py --nom iter0_reference
  python scripts/roboflow/08_iteration.py --nom iter1_xxx --param epochs=150 lr0=0.005 --note "raison du changement"
  python scripts/roboflow/08_iteration.py --nom v1 --modele yolo26s-pose.pt --dataset dataset_stretch --flou 0.25 --gris 0.01

Options :
  --dataset  dossier du jeu, pour l'entraînement ET le test (défaut dataset/)
  --flou     probabilité de flou (Albumentations)
  --gris     probabilité de niveaux de gris (Albumentations)
"""
import argparse
import subprocess
import sys
from pathlib import Path
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commun"))
from config import CONFIG_REFERENCE, DATASET, MODELE_REFERENCE, RACINE, RESULTATS, RUNS, TABLEAUX  # noqa: E402
from entrainement import entrainer  # noqa: E402


def convertir(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", required=True)
    ap.add_argument("--modele", default=MODELE_REFERENCE)
    ap.add_argument("--param", nargs="*", default=[], help="hyperparamètres modifiés : cle=valeur")
    ap.add_argument("--note", default="", help="pourquoi ces changements")
    ap.add_argument("--device", default="0")
    ap.add_argument("--dataset", default=str(DATASET), help="dossier du jeu (ex. dataset_stretch)")
    ap.add_argument("--flou", type=float, default=0.0, help="probabilité de flou (Albumentations)")
    ap.add_argument("--gris", type=float, default=0.0, help="probabilité de niveaux de gris (Albumentations)")
    args = ap.parse_args()
    dataset = Path(args.dataset).resolve()

    params = {k: convertir(v) for k, v in (p.split("=", 1) for p in args.param)}
    inconnus = [k for k in params if k not in CONFIG_REFERENCE]
    if inconnus:
        print(f"⚠ paramètres absents de la référence (transmis tels quels à YOLO) : {inconnus}")

    projet = RUNS / "iterations"
    r = entrainer(args.modele, args.nom, projet, device=args.device, dataset=dataset,
                  flou=args.flou, gris=args.gris, **params)

    # Évaluation complète sur le test du MÊME jeu (script 06)
    poids = projet / args.nom / "weights" / "best.pt"
    subprocess.run([sys.executable, "-X", "utf8", str(RACINE / "scripts" / "06_evaluer.py"),
                    "--poids", str(poids), "--device", args.device,
                    "--dataset", str(dataset), "--suffixe", "test"], check=True)
    resume = pd.read_csv(RESULTATS / "evaluation" / f"{args.nom}_test" / "eval_resume.csv", index_col=0)["valeur"]

    extras = [f"modele={Path(args.modele).stem}"] if args.modele != MODELE_REFERENCE else []
    extras += [f"dataset={dataset.name}"] if dataset != DATASET.resolve() else []
    extras += [f"flou={args.flou}"] * bool(args.flou) + [f"gris={args.gris}"] * bool(args.gris)
    ligne = dict(
        iteration=args.nom, modifications=" ".join(extras + args.param) or "(référence)", note=args.note,
        epochs_effectuees=r["epochs_effectuees"], duree_min=r["duree_entrainement_min"],
        boite_P=r["boite_precision"], boite_R=r["boite_rappel"], boite_F1=round(r["boite_f1"], 4),
        boite_mAP50=r["boite_mAP50"], boite_mAP50_95=r["boite_mAP50-95"],
        pose_mAP50=r["pose_mAP50"], pose_mAP50_95=r["pose_mAP50-95"],
        detectees=resume.get("detectees"), faux_negatifs=resume.get("faux_negatifs"),
        faux_positifs=resume.get("faux_positifs"), iou_moyen=resume.get("iou_moyen"),
        type_ok_pct=resume.get("exactitude_type_%"), couleur_ok_pct=resume.get("exactitude_couleur_%"),
        erreur_volume_ml=resume.get("erreur_volume_moy_ml"),
        poids=str(poids),
    )
    TABLEAUX.mkdir(parents=True, exist_ok=True)
    fichier = TABLEAUX / "iterations.csv"
    df = pd.read_csv(fichier) if fichier.exists() else pd.DataFrame()
    df = df[df.get("iteration", pd.Series(dtype=str)) != args.nom] if len(df) else df
    df = pd.concat([df, pd.DataFrame([ligne])], ignore_index=True)
    df.to_csv(fichier, index=False)

    cols = ["iteration", "modifications", "epochs_effectuees", "duree_min", "boite_mAP50_95", "pose_mAP50_95",
            "detectees", "type_ok_pct", "couleur_ok_pct", "erreur_volume_ml"]
    print("\n=== HISTORIQUE DES ITÉRATIONS (jeu de test) ===")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
