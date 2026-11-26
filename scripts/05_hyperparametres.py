"""05 - Étude de l'influence des hyperparamètres (chapitre VI).

Pour chaque étude, UN SEUL paramètre varie ; tous les autres restent à la
configuration de référence (config.CONFIG_REFERENCE) avec le modèle de référence.

  epochs        VI.1   50 / 100 / 200
  batch         VI.2   8 / 16 / 32
  imgsz         VI.3   480 / 640 / 960
  lr0           VI.4   0.001 / 0.01 / 0.05
  augmentation  VI.5   A_aucune / B_defaut / D_adaptee

Sorties : runs/hyperparametres/<etude>_<valeur>/
          resultats/tableaux/hyperparam_<etude>.csv
          resultats/figures/hyperparam_<etude>.png
          resultats/tableaux/hyperparam_synthese.csv  (VI.6)

Usage : python scripts/05_hyperparametres.py --etude all
        python scripts/05_hyperparametres.py --etude batch imgsz --device 0
Un run déjà terminé n'est pas relancé (on peut interrompre et reprendre).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import AUGMENTATIONS, CONFIG_REFERENCE, ETUDES, FIGURES, MODELE_REFERENCE, RUNS, TABLEAUX  # noqa: E402
from entrainement import entrainer, tracer_courbes  # noqa: E402

COLS = ["run", "epochs", "imgsz", "batch", "lr0", "epochs_effectuees", "duree_entrainement_min",
        "inference_ms", "boite_precision", "boite_rappel", "boite_f1", "boite_mAP50", "boite_mAP50-95",
        "pose_mAP50", "pose_mAP50-95"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etude", nargs="+", default=["all"], choices=["all", *ETUDES])
    ap.add_argument("--modele", default=MODELE_REFERENCE)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    etudes = list(ETUDES) if "all" in args.etude else args.etude

    projet = RUNS / "hyperparametres"
    TABLEAUX.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    synthese = []
    for etude in etudes:
        resultats = []
        for valeur in ETUDES[etude]:
            params = dict(AUGMENTATIONS[valeur]) if etude == "augmentation" else {etude: valeur}
            # même réglage que la référence -> un seul entraînement partagé par toutes les études
            nom = "reference" if all(CONFIG_REFERENCE.get(k) == v for k, v in params.items()) \
                else f"{etude}_{valeur}"
            r = entrainer(args.modele, nom, projet, device=args.device, **params)
            r["etude"], r["valeur"] = etude, valeur
            resultats.append(r)
        df = pd.DataFrame(resultats)
        df.to_csv(TABLEAUX / f"hyperparam_{etude}.csv", index=False)
        tracer_courbes([r["run"] for r in resultats], projet, FIGURES / f"hyperparam_{etude}.png",
                       f"Influence de « {etude} » (validation)")
        print(f"\n=== Étude {etude} (jeu de test) ===")
        print(df[COLS].to_string(index=False))
        synthese.append(df.sort_values("pose_mAP50-95", ascending=False).iloc[0])

    s = pd.DataFrame(synthese)[["etude", "valeur", "pose_mAP50-95", "boite_mAP50-95", "duree_entrainement_min"]]
    s.to_csv(TABLEAUX / "hyperparam_synthese.csv", index=False)
    print("\n=== SYNTHÈSE : meilleure valeur par étude (VI.6) ===")
    print(s.to_string(index=False))
    print("Étape suivante : python scripts/06_evaluer.py --poids <chemin vers best.pt>")


if __name__ == "__main__":
    main()
