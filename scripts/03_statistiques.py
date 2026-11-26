"""03 - Analyse statistique du dataset (chapitre II.2 et II.4).

Produit dans resultats/figures/ et resultats/tableaux/ :
  - stats_classes_par_split.png / .csv     répartition des classes (II.4.3)
  - stats_type_couleur.png / .csv          type de seringue x couleur (II.4.1, II.4.2)
  - stats_volumes.png                      distribution des volumes calculés par type
  - stats_taille_objets.png                taille relative des objets par classe (II.2.4)
  - stats_dimensions_images.csv            résolutions d'origine (II.2.1)
  - stats_desequilibre.csv                 ratio de déséquilibre (II.4.4)

Usage : python scripts/03_statistiques.py
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "commun"))
from config import CLASSES, CLASSES_LIQUIDE, CLASSES_SERINGUE, DATASET, FIGURES, TABLEAUX  # noqa: E402
from outils import lire_labels  # noqa: E402
from volume import calculer_volume  # noqa: E402

SPLITS = ("train", "val", "test")


def main():
    global DATASET, FIGURES, TABLEAUX
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--resultats", default=None, help="dossier de sortie (défaut : resultats/)")
    args = ap.parse_args()
    DATASET = Path(args.dataset)
    if args.resultats:
        FIGURES, TABLEAUX = Path(args.resultats) / "figures", Path(args.resultats) / "tableaux"
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLEAUX.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(DATASET / "manifest.csv")
    taille = {r.image: (r.largeur, r.hauteur) for r in man.itertuples()}

    compte = defaultdict(Counter)
    type_couleur = Counter()
    volumes = defaultdict(list)
    aires = defaultdict(list)
    visib = Counter()
    for split in SPLITS:
        for f in sorted((DATASET / "labels" / split).glob("*.txt")):
            if "_dup" in f.stem:
                continue
            objets = lire_labels(f)
            W, H = taille.get(f.stem, (1, 1))
            for o in objets:
                compte[o.nom][split] += 1
                aires[o.nom].append(o.boite[2] * o.boite[3] * 100)
                if o.est_seringue:
                    for v in o.points[:, 2]:
                        visib[{0: "absent", 1: "caché", 2: "visible"}[int(v)]] += 1
                    vol = calculer_volume(o.classe, o.points, W, H)
                    if vol is not None:
                        volumes[o.nom].append(vol)
            ser = [o for o in objets if o.est_seringue]
            liq = [o for o in objets if o.est_liquide]
            for s in ser:
                couleur = CLASSES_LIQUIDE[liq[0].classe] if liq else "vide"
                type_couleur[(s.nom, couleur)] += 1

    # 1. Classes par split
    df = pd.DataFrame({s: [compte[c][s] for c in CLASSES] for s in SPLITS}, index=CLASSES)
    df["total"] = df.sum(axis=1)
    df.to_csv(TABLEAUX / "stats_classes_par_split.csv")
    ax = df[list(SPLITS)].plot.barh(stacked=True, figsize=(9, 4.5), color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_xlabel("Nombre d'objets annotés")
    ax.set_title("Répartition des classes par ensemble")
    for i, t in enumerate(df["total"]):
        ax.text(t + 1, i, str(t), va="center")
    plt.tight_layout()
    plt.savefig(FIGURES / "stats_classes_par_split.png", dpi=150)
    plt.close()

    # 2. Type x couleur
    types = [CLASSES[i] for i in CLASSES_SERINGUE]
    couleurs = list(CLASSES_LIQUIDE.values()) + ["vide"]
    tc = pd.DataFrame([[type_couleur[(t, c)] for c in couleurs] for t in types], index=types, columns=couleurs)
    tc.to_csv(TABLEAUX / "stats_type_couleur.csv")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.imshow(tc.values, cmap="Blues")
    ax.set_xticks(range(len(couleurs)), couleurs)
    ax.set_yticks(range(len(types)), types)
    for i in range(len(types)):
        for j in range(len(couleurs)):
            v = tc.values[i, j]
            ax.text(j, i, v, ha="center", va="center", color="white" if v > tc.values.max() / 2 else "black")
    ax.set_title("Nombre d'images : type de seringue x couleur du liquide")
    plt.tight_layout()
    plt.savefig(FIGURES / "stats_type_couleur.png", dpi=150)
    plt.close()

    # 3. Volumes
    if volumes:
        fig, axes = plt.subplots(1, len(types), figsize=(12, 3.5))
        for ax, t in zip(axes, types):
            cap = CLASSES_SERINGUE[CLASSES.index(t)]
            ax.hist(volumes[t], bins=12, range=(0, cap), color="#4C78A8")
            ax.set_title(f"{t} (n={len(volumes[t])})")
            ax.set_xlabel("volume calculé (ml)")
        axes[0].set_ylabel("images")
        plt.tight_layout()
        plt.savefig(FIGURES / "stats_volumes.png", dpi=150)
        plt.close()

    # 4. Taille des objets
    fig, ax = plt.subplots(figsize=(9, 4))
    noms = [c for c in CLASSES if aires[c]]
    ax.boxplot([aires[c] for c in noms], tick_labels=noms, orientation="horizontal")
    ax.set_xlabel("surface de la boîte (% de l'image)")
    ax.set_title("Taille relative des objets")
    plt.tight_layout()
    plt.savefig(FIGURES / "stats_taille_objets.png", dpi=150)
    plt.close()

    # 5. Dimensions d'origine
    dims = man.groupby(["largeur_origine", "hauteur_origine"]).size().rename("images").reset_index()
    dims.to_csv(TABLEAUX / "stats_dimensions_images.csv", index=False)

    # 6. Déséquilibre
    tot = df["total"][df["total"] > 0]
    deseq = pd.DataFrame({"objets": tot, "part_%": (tot / tot.sum() * 100).round(1),
                          "ratio_vs_max": (tot.max() / tot).round(2)})
    deseq.to_csv(TABLEAUX / "stats_desequilibre.csv")

    print("Répartition des classes :\n", df, "\n")
    print("Type x couleur :\n", tc, "\n")
    print("Dimensions d'origine :\n", dims.to_string(index=False), "\n")
    print("Visibilité des points clés :", dict(visib))
    if len(tot):
        print(f"Déséquilibre max/min : {tot.max()}/{tot.min()} = {tot.max() / tot.min():.1f}")
    print(f"\nFigures : {FIGURES}\nTableaux : {TABLEAUX}")
    print("Étape suivante : python scripts/04_entrainer_modeles.py")


if __name__ == "__main__":
    main()
