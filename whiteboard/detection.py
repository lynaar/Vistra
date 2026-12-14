"""
Fichier : detection.py

Objectif :
Ce fichier assure la détection et le suivi du pointeur dans
les images provenant de la caméra de VISTRA.

Principe général :
Le programme analyse chaque image afin de localiser le pointeur
utilisé par l'utilisateur sur le tableau interactif.

Les méthodes de détection disponibles sont :
- Color : segmentation d'un marqueur de couleur à partir de HSV.
- Skin : segmentation de la peau à partir de YCrCb.
- MediaPipe : détection de la main et de ses points caractéristiques.

Étapes principales de la détection classique :

1. Réduction de la résolution de l'image pour diminuer
   le coût du traitement.

2. Conversion de l'image BGR vers HSV ou YCrCb.

3. Segmentation par seuillage afin de construire un masque binaire.

4. Nettoyage du masque par les opérations morphologiques
   Opening et Closing.

5. Extraction des composantes connexes pour identifier
   les régions candidates.

6. Sélection de la plus grande région respectant les limites
   de surface définies dans la configuration.

7. Calcul de la position du pointeur à partir du centroïde,
   du point supérieur ou d'un point extrême.

8. Conversion des coordonnées de l'image réduite vers
   les coordonnées de l'image originale.

Stabilisation du suivi :
- ROI : recherche prioritaire autour de la dernière position connue.
- Confirmation : plusieurs détections consécutives sont nécessaires.
- Holding : conservation temporaire de la dernière position.
- Lost : réinitialisation du suivi après une absence prolongée.

Résultat :
La fonction detect() retourne un objet Detection contenant
la position, la surface, le rectangle englobant et l'état du suivi.

"""
import threading

import numpy as np

from . import imgproc as ip


class Detection:
    def __init__(self, found=False, x=0.0, y=0.0, area=0, bbox=None,
                 state="lost", roi=None, mask=None):
        self.found = found        # usable position available
        self.fresh = False        # True if measured in this frame
        self.x, self.y = x, y     # full-resolution image coordinates
        self.area = area
        self.bbox = bbox          # (x0, y0, x1, y1) full resolution
        self.state = state        # tracking / holding / confirming / lost
        self.roi = roi
        self.mask = mask          # downscaled mask (debug display only)


class PointerDetector:
    def __init__(self, dcfg):
        self.configure(dcfg)
        self.reset()

    def configure(self, dcfg): #charger la configuration du détecteur.
        self.cfg = dcfg
        if not hasattr(self, "_mp"):
            self._mp, self.mp_error = None, None #detecteur MediaPipe (réseau de neurones) pour la détection de la main
            self._mp_thread = None
            self._messages = []
            self.fallback_method = None       # method to go back to if MediaPipe fails
        self.ds = max(1, int(dcfg.get("downscale", 2))) # 4 point pixels en moins h/2 et w/2 pour réduire le bruit et accélérer le traitement.

    @property
    def mp_loading(self): #vérifier si le chargement de MediaPipe est toujours en cours.
        return self._mp_thread is not None and self._mp_thread.is_alive()

    def mp_hand(self):
        """MediaPipe detector, or None while it is still loading / unavailable.

        Loading (import of the library, download of the 8 MB model the first
        time, creation of the network) can take several seconds. It runs in a
        background thread so that the interface never freezes; the detector
        simply reports "no hand" until it is ready. The outcome is queued as
        a message (pop_message) and the reason of a failure is in mp_error.
        """
        if self._mp is not None:
            return self._mp
        if not self.mp_loading and self.mp_error is None:
            path = self.cfg.get("mediapipe_model", "models/hand_landmarker.task")
            self._mp_thread = threading.Thread(target=self._load_mp, args=(path,), daemon=True)
            self._mp_thread.start()
        return None

    def _load_mp(self, path): #charger réellement le détecteur MediaPipe.
        try:
            from .mp_hand import MediaPipeHand
            self._mp = MediaPipeHand(path)
            self._messages.append(("ok", "MediaPipe ready: pointer = index fingertip (landmark 8)"))
        except Exception as e:
            self.mp_error = str(e) or e.__class__.__name__
            print("[whiteboard] MediaPipe error:", self.mp_error)
            self._messages.append(("error", "MediaPipe unavailable: " + self.mp_error[:90]))

    def pop_message(self): #récupérer le prochain message enregistré.
        return self._messages.pop(0) if self._messages else None

    def reset(self): #réinitialiser le suivi du pointeur.
        self.prev = None          # last position in small-image coordinates
        self.hits = 0
        self.misses = 0
        self.last = Detection()

    # ------------------------------------------------------------------
    def segment(self, small_bgr):
        """Steps 2-4: colour conversion, threshold, morphology."""
        c = self.cfg
        if c.get("method", "color") == "skin": 
            ycc = ip.bgr_to_ycrcb(small_bgr) #detecter la peau dans l'image en convertissant l'image BGR en YCrCb.
            lo, hi = c["ycrcb_range"] #borne inférieure et supérieure pour la détection de la peau.
            mask = ip.in_range(ycc, lo, hi) #convertir l'image YCrCb en masque binaire où les pixels correspondant à la peau sont blancs et les autres sont noirs.
        else:
            hsv = ip.bgr_to_hsv(small_bgr) #methode par défaut: détecter le marqueur coloré dans l'image en convertissant l'image BGR en HSV. 
            mask = ip.hsv_threshold(hsv, c["hsv_ranges"])
        mask = ip.opening(mask, int(c.get("open_size", 3)))
        mask = ip.closing(mask, int(c.get("close_size", 5)))
        return mask

    # -----------------------------------------------------------------
    # selection du meileur candidat de blob (la plus grande composante connexe dans les limites de surface)
    def _best_blob(self, mask, ox, oy):
        """Steps 5-6: largest component within the area limits."""
        comps = ip.connected_components(mask) #trouver les objets blancs séparés dans le masque binaire et calculer leurs caractéristiques.
        if comps.n == 0:
            return None
        a_full = comps.area * self.ds * self.ds #calculer la surface de chaque composante connexe en pixels de l'image originale (avant le downsampling).
        ok = (a_full >= self.cfg["min_area"]) & (a_full <= self.cfg["max_area"]) #eliminer les composantes qui sont trop petites ou trop grandes pour être le marqueur.
        if not np.any(ok):
            return None
        idx = int(np.argmax(np.where(ok, comps.area, -1))) #trouver l'indice de la composante connexe avec la plus grande surface parmi celles qui sont dans les limites de surface.
        mode = self.cfg.get("fingertip", "centroid")
        if mode == "top":
            px, py = comps.top_x[idx], comps.y0[idx]
        elif mode == "extreme":
            px, py = self._fingertip(comps, idx, mask.shape)
        else:
            px, py = comps.cx[idx], comps.cy[idx]
        return {
            "x": px + ox, "y": py + oy, "area": int(a_full[idx]),
            "bbox": (comps.x0[idx] + ox, comps.y0[idx] + oy,
                     comps.x1[idx] + ox, comps.y1[idx] + oy),
        }

    # -----------------------------------------------------------------
    # estimer l'extrémité du doigt à partir d'une région détectée.
    @staticmethod
    def _fingertip(comps, idx, shape):
        """1. Récupérer les lignes et les extrémités des segments appartenant à la composante.
           2. Construire les coordonnées des points candidats.
           3. Ignorer les points situés trop près des bords de l'image.
           4. Calculer la distance au carré entre chaque candidat et le centroïde.
           5. Sélectionner le point ayant la plus grande distance."""
        
            # formule utiliser d^2=(x-c_x)^2+(y-c_y)^2

        rows, starts, ends, lab = comps.runs
        sel = lab == idx
        r = rows[sel].astype(float)
        xs = np.concatenate([starts[sel], ends[sel] - 1]).astype(float)
        ys = np.concatenate([r, r])
        h, w = shape
        inner = (xs > 1) & (xs < w - 2) & (ys > 1) & (ys < h - 2)
        if not np.any(inner):
            return comps.cx[idx], comps.cy[idx]
        xs, ys = xs[inner], ys[inner]
        d2 = (xs - comps.cx[idx]) ** 2 + (ys - comps.cy[idx]) ** 2
        k = int(np.argmax(d2))
        return xs[k], ys[k]
    
    #------------------------------------------------------------------
    # détecter la main et de récupérer la position de l'extrémité de l'index.
    @staticmethod
    def _mp_detect(hand, frame, full, roi_board):
        """1. Choisit l'image complète full si elle est disponible, sinon utilise frame.
           2. Calcule le rapport de résolution entre les deux images.
           3. Si une région du tableau roi_board est disponible, elle découpe cette région en ajoutant une marge de 25 %.
           4. Envoie l'image découpée au détecteur MediaPipe.
           5. Récupère les coordonnées des landmarks.
           6. Convertit les coordonnées dans le repère de l'image de travail.
           7. Retourne le landmark numéro 8."""
        src = full if full is not None else frame
        s = src.shape[1] / float(frame.shape[1])
        x0 = y0 = 0
        crop = src
        if roi_board is not None:
            bx0, by0, bx1, by1 = roi_board
            mx, my = 0.25 * (bx1 - bx0), 0.25 * (by1 - by0)      # margin: arm / hand outside the board
            x0 = int(max(0, (bx0 - mx) * s))
            y0 = int(max(0, (by0 - my) * s))
            x1 = int(min(src.shape[1], (bx1 + mx) * s))
            y1 = int(min(src.shape[0], (by1 + my) * s))
            if x1 - x0 > 32 and y1 - y0 > 32:
                crop = src[y0:y1, x0:x1]
        tip = hand.detect(np.ascontiguousarray(crop))
        if tip is None:
            return None
        hand.landmarks = [((x + x0) / s, (y + y0) / s) for x, y in hand.landmarks] #ajouter les reperes roi
        return hand.landmarks[8]

    
    #------------------------------------------------------------------
    #analyser une image de caméra, détecter le pointeur, stabiliser sa position et retourner un objet
    def detect(self, frame, want_mask=False, full=None, roi_board=None):
        ds = self.ds
        sh, sw = frame.shape[0] // ds, frame.shape[1] // ds # downsampled dimensions
        blob, roi, full_mask = None, None, None
        use_mp = self.cfg.get("method") == "mediapipe"

        # --- MediaPipe: neural hand landmarks, pointer = landmark 8 -------
        if use_mp:
            hand = self.mp_hand()
            tip = self._mp_detect(hand, frame, full, roi_board) if hand is not None else None
            if tip is not None:
                lm = np.asarray(hand.landmarks)
                blob = {"full": True, "x": tip[0], "y": tip[1], "area": 0,
                        "bbox": (lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max())}

        # --- search in the ROI around the previous position first --------
        # only the ROI is downsampled and segmented (about 10x fewer pixels)
        #'il est plus rapide de rechercher le pointeur près de sa position précédente que d'analyser toute l'image.
        if not use_mp and self.prev is not None:
            m = max(8, int(self.cfg.get("roi_margin", 80)) // ds)
            px, py = self.prev #position horizentale et verticale du pointeur dans l'image réduite.
            x0, y0 = max(0, int(px) - m), max(0, int(py) - m) #coin supérieur gauche du rectangle de recherche autour de la dernière position connue du pointeur.
            x1, y1 = min(sw, int(px) + m), min(sh, int(py) + m) #coin inférieur droit du rectangle de recherche autour de la dernière position connue du pointeur.
            if x1 - x0 > 4 and y1 - y0 > 4:
                crop = ip.box_downsample(frame[y0 * ds:y1 * ds, x0 * ds:x1 * ds], ds)
                mask = self.segment(crop)
                blob = self._best_blob(mask, x0, y0)
                roi = (x0 * ds, y0 * ds, x1 * ds, y1 * ds)
                if want_mask:
                    full_mask = np.zeros((sh, sw), bool)
                    full_mask[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
        # --- Rechercher dans toute l'image---------------------------------
        if blob is None and not use_mp:
            small = ip.box_downsample(frame, ds)
            mask = self.segment(small)
            blob = self._best_blob(mask, 0, 0)
            roi = None
            if want_mask:
                full_mask = mask
        #Construire le résultat
        det = Detection(mask=full_mask, roi=roi)
        if blob is not None:
            self.hits += 1 #compter le nombre de détections consécutives pour confirmer le pointeur.
            self.misses = 0
            if blob.get("full"):          # MediaPipe: already full-resolution pixels
                det.x, det.y = blob["x"], blob["y"]
                det.bbox = tuple(int(v) for v in blob["bbox"])
            else:
                self.prev = (blob["x"], blob["y"])   #coordoner reduit
                # small-image pixel centre -> full-resolution coordinates
                det.x = (blob["x"] + 0.5) * ds - 0.5
                det.y = (blob["y"] + 0.5) * ds - 0.5
                b = blob["bbox"]
                det.bbox = (b[0] * ds, b[1] * ds, (b[2] + 1) * ds - 1, (b[3] + 1) * ds - 1) #convertir les coordonnées du rectangle englobant de l'image réduite vers l'image originale.
            det.area = blob["area"]
            if self.hits >= int(self.cfg.get("confirm_frames", 2)): #confirmation du pointeur après un certain nombre de détections consécutives.
                det.found, det.fresh, det.state = True, True, "tracking"
            else:
                det.state = "confirming"
        else:
            self.misses += 1 # compter les détections perdues
            if self.last.found and self.misses <= int(self.cfg.get("lost_frames", 6)): 
                # conserver la dernière position connue du pointeur pendant un certain nombre de frames après sa perte.
                det.found, det.state = True, "holding"
                det.x, det.y = self.last.x, self.last.y
                det.area, det.bbox = self.last.area, self.last.bbox
            else:
                self.hits = 0
                self.prev = None
                det.state = "lost"
        self.last = det
        return det

    # ------------------------------------------------------------------
    def sample_color(self, frame, x, y, radius=4):
        """1. Récupérer une petite zone autour du point cliqué.
           2. Convertir cette zone en HSV.
           3. Calculer la médiane de H, S et V.
           4. Construire un intervalle de tolérance autour de la teinte.
           5. Enregistrer cet intervalle dans self.cfg["hsv_ranges"].
           6. Sélectionner automatiquement la méthode color.
           7. Réinitialiser le suivi."""
        h, w = frame.shape[:2]
        x, y = int(round(x)), int(round(y))
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        hsv = ip.bgr_to_hsv(frame[y0:y1, x0:x1]).reshape(-1, 3).astype(int)
        hm, sm, vm = [int(np.median(hsv[:, i])) for i in range(3)]
        dh = 14
        lo = [(hm - dh) % 180, max(40, sm - 90), max(40, vm - 100)]
        hi = [(hm + dh) % 180, 255, 255]
        self.cfg["hsv_ranges"] = [[lo, hi]]
        self.cfg["method"] = "color"
        self.reset()
        return hm, sm, vm
