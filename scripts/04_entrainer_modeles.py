"""04 - Entraînement et comparaison des modèles YOLO-pose (chapitre V).

Entraîne les modèles de config.MODELES avec la configuration de référence
(transfer learning depuis les poids pré-entraînés COCO-pose), puis compare :
  - métriques de détection et de points clés sur le jeu de TEST (V.5.1)
  - temps d'entraînement (V.5.2)
  - temps d'inférence (V.5.3)
  - taille et complexité : paramètres, GFLOPs, Mo (V.5.4)

Sorties : runs/modeles/<modele>/ (poids, courbes, matrices de confusion)
          resultats/tableaux/comparaison_modeles.csv
          resultats/figures/comparaison_modeles_courbes.png

Usage : python scripts/04_entrainer_modeles.py [--epochs 100] [--device 0] [--modeles yolo11n-pose.pt ...]
        (--epochs 3 pour un essai rapide du pipeline)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import CONFIG_REFERENCE, FIGURES, MODELES, RUNS, TABLEAUX  # noqa: E402
from entrainement import entrainer, tracer_courbes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", default=MODELES)
    ap.add_argument("--epochs", type=int, default=CONFIG_REFERENCE["epochs"])
    ap.add_argument("--device", default=None, help="0 = GPU, cpu = processeur (auto par défaut)")
    args = ap.parse_args()

    projet = RUNS / "modeles"
    resultats = []
    for m in args.modeles:
        nom = Path(m).stem + (f"_e{args.epochs}" if args.epochs != CONFIG_REFERENCE["epochs"] else "")
        resultats.append(entrainer(m, nom, projet, device=args.device, epochs=args.epochs))

    TABLEAUX.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(resultats)
    df.to_csv(TABLEAUX / "comparaison_modeles.csv", index=False)
    tracer_courbes([r["run"] for r in resultats], projet, FIGURES / "comparaison_modeles_courbes.png",
                   "Comparaison des modèles (validation)")

    cols = ["run", "parametres_M", "GFLOPs", "taille_Mo", "duree_entrainement_min", "inference_ms",
            "boite_precision", "boite_rappel", "boite_f1", "boite_mAP50", "boite_mAP50-95",
            "pose_mAP50", "pose_mAP50-95"]
    print("\n=== COMPARAISON (jeu de test) ===")
    print(df[cols].to_string(index=False))
    meilleur = df.sort_values("pose_mAP50-95", ascending=False).iloc[0]
    print(f"\nMeilleur modèle (mAP50-95 points clés) : {meilleur['run']}  ->  {meilleur['poids']}")
    print(f"Tableau : {TABLEAUX / 'comparaison_modeles.csv'}")
    print("Étape suivante : python scripts/05_hyperparametres.py")


if __name__ == "__main__":
    main()
