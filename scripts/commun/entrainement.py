"""Fonctions communes aux scripts 04 (modèles) et 05 (hyperparamètres).

entrainer(...) : entraîne un modèle, l'évalue sur le jeu de TEST, mesure temps,
taille et complexité, et enregistre tout dans metriques.json. Si le run existe
déjà (metriques.json présent), il est relu au lieu d'être relancé : on peut donc
interrompre puis relancer un script sans tout recommencer.
"""
import json
import time
from pathlib import Path

import pandas as pd

from config import CONFIG_REFERENCE, DATASET, ecrire_data_yaml


def _lire_metriques(m):
    rd = {k.strip(): float(v) for k, v in m.results_dict.items()}
    res = {}
    for suffixe, nom in (("B", "boite"), ("P", "pose")):
        p = rd.get(f"metrics/precision({suffixe})", float("nan"))
        r = rd.get(f"metrics/recall({suffixe})", float("nan"))
        res[f"{nom}_precision"] = p
        res[f"{nom}_rappel"] = r
        res[f"{nom}_f1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        res[f"{nom}_mAP50"] = rd.get(f"metrics/mAP50({suffixe})", float("nan"))
        res[f"{nom}_mAP50-95"] = rd.get(f"metrics/mAP50-95({suffixe})", float("nan"))
    res["inference_ms"] = float(m.speed.get("inference", float("nan")))
    return res


def augmentations_albu(flou=0.0, gris=0.0):
    """Liste de transformations Albumentations passée à Ultralytics (paramètre `augmentations`).

    Toujours fournie, même vide (NoOp) : sinon, dès qu'albumentations est installé,
    Ultralytics ajoute SES transformations par défaut (flou, gris, CLAHE à 1 %), ce qui
    rendrait les nouveaux runs non comparables aux anciens (faits sans albumentations).
    """
    try:
        import albumentations as A
    except ImportError:
        if flou or gris:
            raise SystemExit("--flou / --gris demandent albumentations : pip install albumentations")
        return None
    t = []
    if flou:
        t.append(A.Blur(blur_limit=(3, 3), p=flou))   # noyau 3 px ~ flou « jusqu'à 1,5 px » de Roboflow
    if gris:
        t.append(A.ToGray(p=gris))
    return t or [A.NoOp()]


def entrainer(modele, nom, projet, device=None, dataset=DATASET, flou=0.0, gris=0.0, **params):
    """Entraîne `modele` (ex. 'yolo11n-pose.pt') avec CONFIG_REFERENCE surchargée par `params`.

    dataset : dossier du jeu (défaut dataset/ ; ex. dataset_stretch/)
    flou, gris : probabilités de flou / niveaux de gris (Albumentations)
    """
    from ultralytics import YOLO

    dossier = Path(projet) / nom
    fichier = dossier / "metriques.json"
    if fichier.exists():
        print(f"[déjà fait] {nom} -> relu depuis {fichier}")
        return json.loads(fichier.read_text())

    data_yaml = ecrire_data_yaml(dataset)
    cfg = {**CONFIG_REFERENCE, **params}
    albu = augmentations_albu(flou, gris)
    if albu is not None:
        cfg["augmentations"] = albu
    if device is not None:
        cfg["device"] = device
    print(f"\n=== Entraînement {nom} : {modele} | " +
          ", ".join(f"{k}={cfg[k]}" for k in ("epochs", "imgsz", "batch", "lr0")) + " ===")

    model = YOLO(modele)
    t0 = time.time()
    model.train(data=str(data_yaml), project=str(projet), name=nom, exist_ok=True, plots=True, **cfg)
    duree = time.time() - t0

    meilleur = dossier / "weights" / "best.pt"
    best = YOLO(str(meilleur))
    m = best.val(data=str(data_yaml), split="test", imgsz=cfg["imgsz"], batch=cfg["batch"],
                 project=str(projet), name=f"{nom}_test", exist_ok=True, plots=True,
                 **({"device": device} if device is not None else {}))

    params_total = sum(p.numel() for p in best.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(best.model, cfg["imgsz"]))
    except Exception:
        gflops = float("nan")
    hist = pd.read_csv(dossier / "results.csv")
    hist.columns = [c.strip() for c in hist.columns]

    res = dict(
        run=nom, modele=modele, **{k: cfg[k] for k in ("epochs", "imgsz", "batch", "lr0")},
        epochs_effectuees=int(hist["epoch"].max()) if "epoch" in hist else None,
        duree_entrainement_min=round(duree / 60, 2),
        parametres_M=round(params_total / 1e6, 2), GFLOPs=round(gflops, 2),
        taille_Mo=round(meilleur.stat().st_size / 1e6, 2),
        poids=str(meilleur),
        **{k: round(v, 4) for k, v in _lire_metriques(m).items()},
    )
    fichier.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"-> test : mAP50-95 boîte={res['boite_mAP50-95']:.3f}  pose={res['pose_mAP50-95']:.3f}  "
          f"durée={res['duree_entrainement_min']} min")
    return res


def tracer_courbes(runs, projet, fichier, titre):
    """Superpose les courbes de validation de plusieurs runs (chapitres V.4 et VI)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colonnes = [("metrics/mAP50-95(B)", "mAP50-95 boîtes (val)"),
                ("metrics/mAP50-95(P)", "mAP50-95 points clés (val)"),
                ("val/box_loss", "perte boîtes (val)"),
                ("val/pose_loss", "perte points clés (val)")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for run in runs:
        csv = Path(projet) / run / "results.csv"
        if not csv.exists():
            continue
        h = pd.read_csv(csv)
        h.columns = [c.strip() for c in h.columns]
        for ax, (col, lab) in zip(axes, colonnes):
            if col in h:
                ax.plot(h["epoch"], h[col], label=run)
                ax.set_title(lab)
                ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle(titre)
    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    plt.close()
