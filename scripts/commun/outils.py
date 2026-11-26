"""Fonctions communes : lecture/écriture des labels YOLO-pose, géométrie, dessin."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from config import CLASSES, CLASSES_LIQUIDE, CLASSES_SERINGUE, NB_POINTS, POINTS_CLES

EXTENSIONS_IMAGES = (".jpeg", ".jpg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------------------
# Objets annotés
# ---------------------------------------------------------------------------
@dataclass
class Objet:
    """Un objet annoté ou prédit. Coordonnées NORMALISÉES (0..1)."""
    classe: int
    boite: tuple                       # (cx, cy, w, h)
    points: np.ndarray = field(default_factory=lambda: np.zeros((NB_POINTS, 3)))  # (x, y, v)
    confiance: float = 1.0

    @property
    def nom(self):
        return CLASSES[self.classe]

    @property
    def est_seringue(self):
        return self.classe in CLASSES_SERINGUE

    @property
    def est_liquide(self):
        return self.classe in CLASSES_LIQUIDE

    @property
    def xyxy(self):
        cx, cy, w, h = self.boite
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def ligne_yolo(self):
        vals = [*self.boite]
        for x, y, v in self.points:
            vals += [x, y, int(v)] if v > 0 else [0, 0, 0]
        txt = " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals)
        return f"{self.classe} {txt}"


def lire_labels(chemin):
    """Lit un fichier label YOLO-pose -> liste d'Objet."""
    objets = []
    chemin = Path(chemin)
    if not chemin.exists():
        return objets
    for n, ligne in enumerate(chemin.read_text().splitlines(), 1):
        p = ligne.split()
        if not p:
            continue
        attendu = 5 + 3 * NB_POINTS
        if len(p) != attendu:
            raise ValueError(f"{chemin.name}:{n} -> {len(p)} valeurs au lieu de {attendu}")
        v = list(map(float, p[1:]))
        objets.append(Objet(int(p[0]), tuple(v[:4]), np.array(v[4:]).reshape(NB_POINTS, 3)))
    return objets


def ecrire_labels(chemin, objets):
    Path(chemin).write_text("\n".join(o.ligne_yolo() for o in objets) + ("\n" if objets else ""))


def objets_depuis_prediction(r, seuil_point=0.5):
    """Convertit un résultat Ultralytics (pose) en liste d'Objet normalisés."""
    objets = []
    if r.boxes is None or len(r.boxes) == 0:
        return objets
    boites = r.boxes.xywhn.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    kxy = r.keypoints.xyn.cpu().numpy() if r.keypoints is not None else None
    kconf = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) else None
    for i, (b, c, s) in enumerate(zip(boites, classes, confs)):
        pts = np.zeros((NB_POINTS, 3))
        if c in CLASSES_SERINGUE and kxy is not None:
            pts[:, :2] = kxy[i]
            vis = (kconf[i] >= seuil_point) if kconf is not None else np.ones(NB_POINTS, bool)
            pts[:, 2] = np.where(vis & (kxy[i].sum(1) > 0), 2, 0)
        objets.append(Objet(int(c), tuple(map(float, b)), pts, float(s)))
    return objets


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def trouver_image(nom, dossiers):
    """Cherche une image par son nom (sans tenir compte de l'extension)."""
    stem = Path(nom).stem
    for d in dossiers:
        for ext in EXTENSIONS_IMAGES:
            for e in (ext, ext.upper()):
                c = Path(d) / f"{stem}{e}"
                if c.exists():
                    return c
    return None


def ouvrir_image(chemin):
    """Ouvre une image en appliquant la rotation EXIF (indispensable pour les photos iPhone)."""
    return ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")


def redimensionner(im, taille_max):
    w, h = im.size
    k = taille_max / max(w, h)
    if k >= 1:
        return im
    return im.resize((round(w * k), round(h * k)), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Géométrie
# ---------------------------------------------------------------------------
def boite_depuis_points(pts):
    """pts : array (n, 2) normalisé -> (cx, cy, w, h)."""
    pts = np.clip(np.asarray(pts, float), 0, 1)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def iou(a, b):
    """IoU entre deux boîtes (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def contenance(petite, grande):
    """Part de la boîte 'petite' incluse dans 'grande' (0..1)."""
    ix = max(0.0, min(petite[2], grande[2]) - max(petite[0], grande[0]))
    iy = max(0.0, min(petite[3], grande[3]) - max(petite[1], grande[1]))
    aire = (petite[2] - petite[0]) * (petite[3] - petite[1])
    return ix * iy / aire if aire > 0 else 0.0


# ---------------------------------------------------------------------------
# Dessin
# ---------------------------------------------------------------------------
COULEURS = {0: (0, 170, 255), 1: (0, 220, 220), 2: (40, 80, 255),
            3: (120, 60, 20), 4: (255, 140, 0), 5: (200, 200, 200)}
COULEURS_POINTS = [(0, 255, 0), (255, 0, 255), (255, 0, 0)]   # grad_0, grad_max, niveau


def _police(taille):
    for nom in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    return ImageFont.load_default()


def dessiner(im, objets, textes=None, epaisseur=None, couleur_fixe=None):
    """Dessine boîtes + points clés. textes : dict {index_objet: texte}."""
    im = im.copy()
    W, H = im.size
    e = epaisseur or max(2, round(max(W, H) / 300))
    d = ImageDraw.Draw(im)
    police = _police(max(14, round(max(W, H) / 45)))
    for i, o in enumerate(objets):
        c = couleur_fixe or COULEURS.get(o.classe, (255, 0, 0))
        x0, y0, x1, y1 = o.xyxy
        d.rectangle((x0 * W, y0 * H, x1 * W, y1 * H), outline=c, width=e)
        if o.est_seringue:
            pts = [(x * W, y * H, v) for x, y, v in o.points]
            if pts[0][2] > 0 and pts[1][2] > 0:
                d.line((pts[0][:2], pts[1][:2]), fill=(255, 255, 255), width=max(1, e // 2))
            for k, (x, y, v) in enumerate(pts):
                if v > 0:
                    r = e * 2.5
                    d.ellipse((x - r, y - r, x + r, y + r), fill=COULEURS_POINTS[k], outline="black")
        txt = (textes or {}).get(i, f"{o.nom} {o.confiance:.2f}" if o.confiance < 1 else o.nom)
        d.text((x0 * W + e, max(0, y0 * H - police.size - e)), txt, fill=c, font=police,
               stroke_width=2, stroke_fill="black")
    return im


def legende_points():
    return " / ".join(f"{n}={c}" for n, c in zip(POINTS_CLES, ["vert", "magenta", "rouge"]))
