"""Calcul du volume et interprétation des détections.

Principe : les 3 points clés de la seringue forment une règle graduée.
    grad_0   = trait 0
    grad_max = trait 10 / 20 / 60 selon le type
    niveau   = face avant du joint du piston

    t = position du niveau projetée sur l'axe grad_0 -> grad_max (0..1)
    volume = capacité x t

La projection sur l'axe rend le calcul insensible à l'orientation de la seringue
et à la distance de prise de vue (c'est un RAPPORT de longueurs).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import CLASSES_LIQUIDE, CLASSES_SERINGUE, CONTENANCE_MIN
from outils import Objet, contenance


def position_niveau(points, largeur=1.0, hauteur=1.0):
    """Retourne t (non borné) et l'écart latéral relatif du niveau à l'axe.

    points : array (3, 3) normalisé (x, y, v). largeur/hauteur : taille de l'image,
    nécessaires pour que les distances soient correctes sur une image non carrée.
    Retourne (None, None) si un point manque.
    """
    p = np.asarray(points, float)
    if (p[:, 2] <= 0).any():
        return None, None
    xy = p[:, :2] * [largeur, hauteur]
    g0, gmax, niv = xy
    axe = gmax - g0
    l2 = float(axe @ axe)
    if l2 < 1e-9:
        return None, None
    t = float((niv - g0) @ axe / l2)
    d = niv - g0
    ecart = float(abs(axe[0] * d[1] - axe[1] * d[0]) / l2)   # distance à l'axe / longueur de l'axe
    return t, ecart


def calculer_volume(classe, points, largeur=1.0, hauteur=1.0):
    """Volume en ml (ou None si non calculable)."""
    if classe not in CLASSES_SERINGUE:
        return None
    t, _ = position_niveau(points, largeur, hauteur)
    if t is None:
        return None
    return CLASSES_SERINGUE[classe] * float(np.clip(t, 0.0, 1.0))


@dataclass
class Resultat:
    seringue: Objet
    capacite: float
    couleur: str                  # marron / orange / transparent / vide
    liquide: Optional[Objet]
    volume: Optional[float]

    def texte(self):
        v = f"{self.volume:.1f} ml" if self.volume is not None else "volume ?"
        return f"{self.capacite:g} ml | {self.couleur} | {v}"


def interpreter(objets, largeur=1.0, hauteur=1.0):
    """Associe à chaque seringue son liquide (boîte contenue) et calcule le volume."""
    seringues = sorted([o for o in objets if o.classe in CLASSES_SERINGUE], key=lambda o: -o.confiance)
    liquides = [o for o in objets if o.classe in CLASSES_LIQUIDE]
    utilises = set()
    resultats = []
    for s in seringues:
        # liquide le plus contenu dans la seringue (à égalité : le plus confiant)
        candidats = [(contenance(l.xyxy, s.xyxy), l.confiance, i)
                     for i, l in enumerate(liquides) if i not in utilises]
        candidats = [c for c in candidats if c[0] >= CONTENANCE_MIN]
        meilleur = max(candidats)[2] if candidats else None
        liquide = liquides[meilleur] if meilleur is not None else None
        if meilleur is not None:
            utilises.add(meilleur)
        resultats.append(Resultat(
            seringue=s,
            capacite=CLASSES_SERINGUE[s.classe],
            couleur=CLASSES_LIQUIDE[liquide.classe] if liquide else "vide",
            liquide=liquide,
            volume=calculer_volume(s.classe, s.points, largeur, hauteur),
        ))
    return resultats


if __name__ == "__main__":
    # Petit test : seringue 20 ml verticale, niveau au tiers -> ~6.7 ml
    pts = np.array([[0.5, 0.2, 2], [0.5, 0.8, 2], [0.5, 0.4, 2]])
    print("20 ml, niveau au tiers :", round(calculer_volume(1, pts), 2), "ml (attendu 6.67)")
    pts = np.array([[0.2, 0.2, 2], [0.8, 0.8, 2], [0.5, 0.5, 2]])
    print("60 ml, diagonale, milieu :", round(calculer_volume(2, pts), 2), "ml (attendu 30)")
    pts = np.array([[0.5, 0.2, 2], [0.5, 0.8, 2], [0.5, 0.1, 2]])
    print("niveau avant grad_0 -> borné :", calculer_volume(1, pts), "ml (attendu 0)")
