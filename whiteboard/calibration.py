"""
calibration.py - Coordinate systems and the image -> board -> screen mapping.

Coordinate systems
------------------
* Image frame  (x, y)  : camera pixels, origin top-left of the camera image.
* Board frame  (X, Y)  : millimetres on the whiteboard plane. The world
                         origin is the UPPER-LEFT corner of the projected
                         area, X to the right, Y downwards.
* Screen frame (u, v)  : pixels of the projected interface (e.g. 1280x720).

Calibration: the operator clicks the 4 corners of the projected area in the
camera image (TL, TR, BR, BL). They correspond to the board points
(0,0), (W,0), (W,H), (0,H). The homography H_ib (image -> board) is
estimated by DLT (geometry.py). Because the projector image exactly covers
the board rectangle, board -> screen is a simple scaling:
        u = X * screen_w / W        v = Y * screen_h / H
"""
import json
import os
import time

import numpy as np

from .geometry import (apply_homography, homography_dlt, is_convex_quad,
                       reprojection_errors)


class Calibration:
    def __init__(self, board_w_mm, board_h_mm, screen_w, screen_h):
        self.W = float(board_w_mm)
        self.H = float(board_h_mm)
        self.sw = int(screen_w) #pixels de l'interface projetée sur le tableau blanc
        self.sh = int(screen_h) #pixels de l'interface projetée sur le tableau blanc
        self.H_ib = None          # image -> board homography
        self.H_bi = None          # board -> image (inverse, for overlays)
        self.image_points = None  # the 4 clicked corners
        self.validation = None    # result of the validation step
        self.timestamp = None

    # ------------------------------------------------------------------
    @property
    def valid(self):
        return self.H_ib is not None

    def board_corners(self):
        return np.array([
            [0, 0], #coin supérieur gauche du tableau blanc
            [self.W, 0],  #coin supérieur droit du tableau blanc
            [self.W, self.H], #coin inférieur droit du tableau blanc
            [0, self.H]], np.float64)# coin inférieur gauche du tableau blanc

    def compute(self, image_points):
        """Estimate H from the 4 clicked corners. Returns (ok, message)."""
        pts = np.asarray(image_points, np.float64).reshape(-1, 2) #convertir les coordonnées des coins cliqués en tableau numpy
        if len(pts) != 4:
            return False, "4 corners are required"
        if not is_convex_quad(pts):
            return False, "corners do not form a convex quadrilateral (order TL,TR,BR,BL?)"
        H = homography_dlt(pts, self.board_corners())
        err = reprojection_errors(H, pts, self.board_corners()) #distance euclidienne entre les coins cliqués et les coins projetés sur le tableau blanc.
        self.H_ib = H
        self.H_bi = np.linalg.inv(H) #calculer l'inverse de la matrice d'homographie pour passer du tableau blanc à l'image.
        self.image_points = pts
        self.validation = None
        self.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        return True, "homography estimated (corner residual %.3f mm)" % err.max()

    # ------------------------------------------------------------------
    # mappings
    # ------------------------------------------------------------------
    def image_to_board(self, x, y): #camera-->tableau blanc
        X, Y = apply_homography(self.H_ib, [[x, y]])[0]
        return float(X), float(Y)

    def board_to_image(self, pts): #tableau blanc-->camera
        return apply_homography(self.H_bi, pts)

    def board_to_screen(self, X, Y): #tableau blanc-->interface projetée sur le tableau blanc
        return X * self.sw / self.W, Y * self.sh / self.H #pixels de l'interface projetée sur le tableau blanc pixel /milimetree

    def screen_to_board(self, u, v): #ecran projeter-->tableau physique
        return u * self.W / self.sw, v * self.H / self.sh

    def image_to_screen(self, x, y):#image camera-->tableau-->ecran projete
        return self.board_to_screen(*self.image_to_board(x, y))

    def inside_board(self, X, Y, margin=0.0):
        return -margin <= X <= self.W + margin and -margin <= Y <= self.H + margin

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, path):
        data = {
            "board_mm": [self.W, self.H],
            "screen_px": [self.sw, self.sh],
            "image_points": None if self.image_points is None else self.image_points.tolist(),
            "H_image_to_board": None if self.H_ib is None else self.H_ib.tolist(),
            "validation": self.validation,
            "timestamp": self.timestamp,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, path):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("image_points") is None:
                return False
            # recompute H from the stored points (board size may have changed)
            ok, _ = self.compute(data["image_points"])
            self.validation = data.get("validation")
            self.timestamp = data.get("timestamp")
            return ok
        except (OSError, ValueError, KeyError):
            return False
