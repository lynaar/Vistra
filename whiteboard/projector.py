"""
projector.py - Display the interface ONLY on the calibrated whiteboard.

Problem
-------
The projector lights the whole wall, but the interface must appear only on
the whiteboard, exactly inside its borders, even when the projector is not
facing the board (keystone). We therefore PRE-DISTORT the interface:

    UI image (1280x720, rectangle)  --H_up-->  projector frame
                                               (the UI rectangle becomes the
                                               quadrilateral where the board
                                               is seen by the projector)

Everything outside that quadrilateral is black (no light on the wall).

How the 4 board corners are found in projector pixels
------------------------------------------------------
1. Camera calibration (calibration.py): the operator clicks the 4 board
   corners c_i in the camera image.
2. Projector-camera calibration (automatic): the projector shows white dots
   at known projector positions p_j; the camera detects each dot (difference
   with a black reference frame + threshold + largest blob). A homography
   H_pc (projector -> camera) is estimated by DLT from the pairs (p_j, cam_j).
3. Board corners in projector pixels:  q_i = H_pc^-1 c_i.
4. H_up = homography(UI corners -> q_i).
Manual alternative: the operator drags the 4 corners q_i directly until the
projected interface fits the board.

Rendering: for every projector pixel p, the UI pixel H_up^-1 p is looked up
(inverse mapping, nearest neighbour). Since H_up is fixed, the index table is
computed ONCE; each frame is then a single np.take (about 2 ms).

The pointer mapping does not change: camera -> board (mm) -> UI pixel, and
the UI pixel is displayed on the board through H_up.
"""
import json
import os

import numpy as np

from .geometry import apply_homography, homography_dlt, is_convex_quad


class ProjectorMapping:
    def __init__(self, proj_w, proj_h, ui_w, ui_h):
        self.pw, self.ph = int(proj_w), int(proj_h)
        self.uw, self.uh = int(ui_w), int(ui_h)
        self.corners = None        # 4 projector points TL, TR, BR, BL
        self.H_up = None           # UI -> projector
        self.H_pu = None           # projector -> UI
        self.enabled = True
        self.info = None           # result of the automatic calibration
        self._map = None           # inverse mapping table (bounding box)
        self._box = None

    @property
    def active(self):
        return self.enabled and self.H_up is not None

    def ui_corners(self): #contruit les 4 coins interface
        return np.array([[0, 0], [self.uw - 1, 0], [self.uw - 1, self.uh - 1], [0, self.uh - 1]], float) #-1=indice commmence a zero 

    def set_corners(self, corners): #calibration manuelle
        q = np.asarray(corners, float).reshape(4, 2) #transforme tableau
        if not is_convex_quad(q): #verification des 4 points
            return False
        self.corners = q #memorise
        self.H_up = homography_dlt(self.ui_corners(), q) #calcul  ui->projecteur
        self.H_pu = np.linalg.inv(self.H_up) #matrice inverse
        self._build_tables()
        return True

    def clear(self):
        self.corners = self.H_up = self.H_pu = None
        self._map = None
    #distination-->source  projecteur -->ui
    def _build_tables(self):
        """Inverse mapping table, computed once: for every projector pixel of
        the board's bounding box, the index of the nearest UI pixel, or a
        sentinel index (a black pixel) when it falls outside the board."""
        x0 = int(max(0, np.floor(self.corners[:, 0].min())))
        x1 = int(min(self.pw, np.ceil(self.corners[:, 0].max()) + 1))
        y0 = int(max(0, np.floor(self.corners[:, 1].min())))
        y1 = int(min(self.ph, np.ceil(self.corners[:, 1].max()) + 1))
        self._box = (x0, y0, x1, y1)
        n_ui = self.uw * self.uh
        self._ext = np.zeros((n_ui + 1, 3), np.uint8)     # UI pixels + 1 black pixel
        if x1 <= x0 or y1 <= y0:
            self._map = None
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        H = self.H_pu #appliquer l'homographie inverse projectuer-->ui
        w = H[2, 0] * xx + H[2, 1] * yy + H[2, 2]
        u = (H[0, 0] * xx + H[0, 1] * yy + H[0, 2]) / w
        v = (H[1, 0] * xx + H[1, 1] * yy + H[1, 2]) / w
        #Arrondir vers le pixel le plus proche
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        ok = (ui >= 0) & (ui < self.uw) & (vi >= 0) & (vi < self.uh)
        self._map = np.where(ok, vi * self.uw + ui, n_ui) #transforme coorodnee 2d en 1d

    def warp(self, ui_img, out): #afficher l'interface deforme
        """Write the pre-distorted interface into the projector frame `out`
        (black outside the board): one np.take per frame (~2 ms)."""
        if self._map is None:
            out[:] = 0
            return out
        x0, y0, x1, y1 = self._box #les limites du rectangle 
        #mettre en zone noir exterieur au rectangle englobant
        out[:y0] = 0
        out[y1:] = 0
        out[y0:y1, :x0] = 0
        out[y0:y1, x1:] = 0
        self._ext[:-1] = ui_img.reshape(-1, 3)
        out[y0:y1, x0:x1] = np.take(self._ext, self._map, axis=0)
        return out

    def proj_to_ui(self, x, y):
        """Projector pixel -> UI pixel (None if outside the board)."""
        if self.H_pu is None:
            return (x, y)
        u, v = apply_homography(self.H_pu, [[x, y]])[0]
        if -1 <= u <= self.uw and -1 <= v <= self.uh:
            return (float(u), float(v))
        return None

    # ------------------------------------------------------------ persistence
    def save(self, path):
        data = {"projector_px": [self.pw, self.ph], "ui_px": [self.uw, self.uh],
                "corners": None if self.corners is None else self.corners.tolist(),
                "enabled": self.enabled, "auto": self.info}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, path):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.enabled = bool(data.get("enabled", True))
            self.info = data.get("auto")
            if data.get("corners") and list(data.get("projector_px", [])) == [self.pw, self.ph]:
                return self.set_corners(data["corners"])
        except (OSError, ValueError, KeyError):
            pass
        return False


def detect_dot(frame, ref, min_peak=30):
    """Find the projected white dot: difference with the black reference,
    threshold at half of the maximum, largest blob, centroid. Returns
    (x, y) in camera pixels or None."""
    from . import imgproc as ip
    diff = frame.astype(np.int16) - ref.astype(np.int16)
    g = np.clip(diff.mean(axis=2), 0, 255)
    peak = float(g.max())
    if peak < min_peak:
        return None
    mask = ip.opening(g > max(min_peak, 0.5 * peak), 3)
    comps = ip.connected_components(mask)
    if comps.n == 0:
        return None
    k = int(np.argmax(comps.area))
    if comps.area[k] < 3 or comps.area[k] > 0.05 * mask.size:
        return None          # nothing, or a global exposure change
    return float(comps.cx[k]), float(comps.cy[k])

"""1. Le problème physique
   
   Le projecteur est placé de biais. L'interface rectangulaire apparaît déformée.
2. Trouver les quatre coins
   
   VISTRA récupère les coins du tableau dans le système de coordonnées du projecteur, automatiquement ou manuellement.
3. Calculer la transformation
   
   Une homographie détermine comment transformer le rectangle de l'interface en quadrilatère.
4. Préparer les correspondances
   
   VISTRA calcule à l'avance quel pixel de l'interface correspond à chaque pixel du projecteur.
5. Afficher l'interface
   
   À chaque image, elle récupère les bonnes couleurs et met en noir tout ce qui est en dehors de la zone utile.
6. Conserver la calibration
   
   Les paramètres sont sauvegardés pour ne pas refaire le réglage à chaque lancement."""