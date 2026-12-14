"""
imgproc.py - Traitement d'images de bas niveau réalisé uniquement avec NumPy.

Ce fichier regroupe les opérations de base implémentées directement dans le projet :
    * réduction de résolution par blocs (réduction du bruit et gain de vitesse)
    * conversion des couleurs BGR vers HSV et BGR vers YCrCb
    * seuillage et segmentation par couleur (avec gestion du retour de la teinte)
    * morphologie binaire (érosion, dilatation, ouverture et fermeture)
    * étiquetage des composantes connexes (codage par plages et union-find)
    * statistiques des régions : aire, centroïde, boîte englobante et point le plus haut

OpenCV n'est pas utilisé dans ce fichier. Chaque fonction travaille sur des tableaux NumPy.
Les images ont la forme H x W x 3 et le type uint8, avec les canaux dans l'ordre BGR.
Les masques binaires ont la forme H x W et contiennent des valeurs booléennes.
"""
import numpy as np


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------
def box_downsample(img, f): #reduction d'image par un facteur f (box filter)
    """
    Réduit l'image d'un facteur entier f en calculant la moyenne de blocs f x f.

    Au lieu de conserver simplement un pixel tous les f pixels, on calcule
    la moyenne de chaque bloc. Cette opération agit comme un filtre passe-bas :
    elle atténue le bruit du capteur et limite le repliement de spectre (aliasing).

    L'implémentation additionne les f*f sous-images décalées.
    Ces additions vectorisées sont plus rapides qu'une réduction sur une vue à 5 dimensions.
    """
    #f=2
    if f <= 1:
        return img
    h, w = img.shape[:2] #recupère la hauteur et la largeur de l'image
    h2, w2 = h // f, w // f #calcule la nouvelle hauteur et largeur après réduction
    acc = np.zeros((h2, w2) + img.shape[2:], np.uint16) #crée un tableau d'accumulation pour stocker les sommes des pixels
    for dy in range(f):
        for dx in range(f):
            acc += img[dy:h2 * f:f, dx:w2 * f:f]
    if f == 2:
        acc >>= 2                 # divide by 4 (0,0), (0,1), (1,0), (1,1)
        return acc.astype(np.uint8)
    return (acc // (f * f)).astype(np.uint8)


def upsample_nearest(mask, f, shape=None): 
    """Nearest-neighbour upsampling agrandir un masque en répétant les pixels. (used only for display)."""
    out = np.repeat(np.repeat(mask, f, axis=0), f, axis=1)
    if shape is not None:
        h, w = shape[:2]
        full = np.zeros((h, w) + out.shape[2:], out.dtype)
        hh, ww = min(h, out.shape[0]), min(w, out.shape[1])
        full[:hh, :ww] = out[:hh, :ww]
        out = full
    return out


# --------------------------------------------------------------------------
# la conversion de couleur pour detection du markeur couleur rouge
# --------------------------------------------------------------------------
def bgr_to_hsv(img):
    """BGR uint8 -> HSV uint8 in OpenCV convention (H in [0,180), S,V [0,255]).

    V = max(R,G,B)          S = (V - min) / V
    H = 60 * (G-B)/delta          if V == R
        60 * (B-R)/delta + 120    if V == G
        60 * (R-G)/delta + 240    if V == B      (then H/2 to fit in 8 bits)
    """
    f = img.astype(np.float32) * (1.0 / 255.0) #conversion de l'image en float32 et normalisation des valeurs entre 0 et 1
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = np.maximum(np.maximum(r, g), b) #luminosite
    mn = np.minimum(np.minimum(r, g), b) 
    delta = v - mn
    s = np.where(v > 0, delta / np.maximum(v, 1e-6), 0.0) #saturation

    safe = np.maximum(delta, 1e-6)
    h = np.zeros_like(v) #teinte
    is_r = (v == r)
    is_g = (v == g) & ~is_r
    is_b = ~is_r & ~is_g
    h = np.where(is_r, 60.0 * (g - b) / safe, h) #rouge max
    h = np.where(is_g, 60.0 * (b - r) / safe + 120.0, h) #vert max
    h = np.where(is_b, 60.0 * (r - g) / safe + 240.0, h) #bleu max
    h = np.where(delta > 1e-6, h, 0.0) #si delta est supérieur à 1e-6, on utilise h, sinon 0
    h = np.mod(h, 360.0) #ramener h dans l'intervalle [0, 360)

    out = np.empty(img.shape, np.uint8)
    out[..., 0] = np.mod(np.round(h * 0.5), 180).astype(np.uint8) #conversion de h en [0, 180) pour OpenCV
    out[..., 1] = np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8) #conversion de s en [0, 255]
    out[..., 2] = np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8) #conversion de v en [0, 255]
    return out
    #C'est pratique pour rechercher une couleur particulière dans une image, même si la luminosité varie un peu.


#Y : la luminance cr: la diff entre rouge et luminance cb: la diff entre bleue et luminance
def bgr_to_ycrcb(img):
    """BGR uint8 -> YCrCb uint8 (ITU-R BT.601, same formula as OpenCV)."""
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    out = np.empty(img.shape, np.uint8)
    out[..., 0] = np.clip(np.round(y), 0, 255)
    out[..., 1] = np.clip(np.round(cr), 0, 255)
    out[..., 2] = np.clip(np.round(cb), 0, 255)
    return out


# --------------------------------------------------------------------------
# seuillage et segmentation par couleur
# --------------------------------------------------------------------------
def in_range(img, lo, hi):
    """Per-channel inclusive range test -> bool mask (like cv2.inRange)."""
    lo = np.asarray(lo, np.uint8)
    hi = np.asarray(hi, np.uint8)
    return np.all((img >= lo) & (img <= hi), axis=2) #les bornes de seuillage


def hsv_threshold(hsv, ranges): #seuillage HSV avec gestion du retour de la teinte (pour le rouge)
    """OR of several HSV ranges. If Hmin > Hmax the hue interval wraps
    around 180 (needed for red, whose hue is both near 0 and near 179)."""
    mask = np.zeros(hsv.shape[:2], bool) #masque vide de la même taille que l'image HSV booléenne
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    for lo, hi in ranges:
        if lo[0] <= hi[0]:
            mh = (h >= lo[0]) & (h <= hi[0])
        else:
            mh = (h >= lo[0]) | (h <= hi[0])
        mask |= mh & (s >= lo[1]) & (s <= hi[1]) & (v >= lo[2]) & (v <= hi[2]) #verifie si les pixels sont dans la plage de teinte, saturation et valeur spécifiée
    return mask


# --------------------------------------------------------------------------
# opération de minimum ou de maximum sur un voisinage carré.
# --------------------------------------------------------------------------
def _separable_op(mask, k, op, pad_value):
    #dilation et érosion sont des opérations morphologiques binaires qui 
    #peuvent être implémentées comme des filtres minimum ou maximum sur
    #un voisinage carré.
    """Apply a k x k square min/max filter as two 1-D passes (rows, cols).

    A square structuring element is separable: max over a k x k window =
    max over k columns of (max over k rows). This costs 2k instead of k^2
    array operations.
    """
    r = k // 2 #rayon du voisinage
    out = mask
    for axis in (0, 1):
        pw = [(0, 0), (0, 0)]
        pw[axis] = (r, r)
        p = np.pad(out, pw, constant_values=pad_value) #dilation: pad_value=False, erosion: pad_value=True
        n = out.shape[axis]
        if axis == 0: #vertical
            acc = p[0:n].copy()
            for d in range(1, k):
                op(acc, p[d:d + n], out=acc)
        else: #horizontal
            acc = p[:, 0:n].copy()
            for d in range(1, k):
                op(acc, p[:, d:d + n], out=acc)
        out = acc #mise  jour
    return out

# --------------------------------------------------------------------------
# Morphologie binaire 
# agrandir les zones blanches du masque.
#  Blanc (True) : pixel appartenant à l'objet.
#  Noir (False) : arrière-plan.
# --------------------------------------------------------------------------
def dilate(mask, k=3, iterations=1): #agrandir les zones blanches du masque.
    for _ in range(iterations):
        mask = _separable_op(mask, k, np.logical_or, False)
    return mask


def erode(mask, k=3, iterations=1): #retrécir les zones blanches du masque.
    # padding with True so that the image border does not erode the blob
    for _ in range(iterations):
        mask = _separable_op(mask, k, np.logical_and, True)
    return mask


def opening(mask, k=3): #ouverture: erosion suivie de dilation
    """Erosion followed by dilation: removes objects smaller than k."""
    if k <= 1:
        return mask
    return dilate(erode(mask, k), k)


def closing(mask, k=3): #fermeture: dilation suivie d'erosion
    """Dilation followed by erosion: fills small holes and gaps."""
    if k <= 1:
        return mask
    return erode(dilate(mask, k), k)


# --------------------------------------------------------------------------
# Connected components (run-length encoding + union-find)
# --------------------------------------------------------------------------
def find_runs(mask): #decouper chaque ligne du masque en plages de pixels consécutifs appartenant à l'objet (True).
    """Run-length encode a binary mask.

    Returns (rows, starts, ends) with `ends` exclusive. Runs are found with a
    horizontal difference: +1 marks the start of a run, -1 its end.
    """
    h, w = mask.shape
    p = np.zeros((h, w + 2), np.int8)
    p[:, 1:-1] = mask #1= start of a run, -1= end of a run
    d = np.diff(p, axis=1) #horizontal difference: +1 marks the start of a run, -1 its end
    rows, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)
    return rows, starts, ends


class Components:
    """Statistics of the connected components of a mask."""

    def __init__(self, n=0):
        self.n = n
        self.area = np.zeros(n)
        self.cx = np.zeros(n)
        self.cy = np.zeros(n)
        self.x0 = np.zeros(n, int)
        self.y0 = np.zeros(n, int)
        self.x1 = np.zeros(n, int)
        self.y1 = np.zeros(n, int)
        self.top_x = np.zeros(n)
        self.runs = None          # (rows, starts, ends, label) for painting


def connected_components(mask, connectivity=8):
    #trouver les objets blancs séparés 
    # dans un masque binaire et calculer leurs caractéristiques.
    # ============================================================================
# FONCTION : connected_components()
# ============================================================================
#
# OBJECTIF :
# Identifier les différentes régions connexes (objets) présentes dans un
# masque binaire et calculer leurs caractéristiques géométriques.
#
# Une composante connexe est un ensemble de pixels blancs reliés entre eux.
# La fonction permet donc de distinguer les différents objets détectés
# dans le masque, par exemple les différentes zones correspondant à une
# couleur recherchée.
#
# PRINCIPE DE FONCTIONNEMENT - ÉTAPES :
#
# 1. EXTRACTION DES PLAGES HORIZONTALES :
#    Appeler find_runs() pour représenter les pixels blancs sous forme de
#    segments horizontaux. Chaque segment est défini par sa ligne, sa
#    position de début et sa position de fin.
#
# 2. INITIALISATION DE UNION-FIND :
#    Considérer initialement chaque plage comme un groupe indépendant.
#    La structure Union-Find permet de rechercher et de fusionner les groupes
#    qui appartiennent au même objet.
#
# 3. COMPARAISON DES PLAGES :
#    Comparer les plages de deux lignes consécutives pour déterminer si elles
#    sont connectées.
#    - Connexité 4 : les plages doivent se chevaucher horizontalement.
#    - Connexité 8 : les plages peuvent également se toucher en diagonale.
#
# 4. FUSION DES GROUPES :
#    Lorsque deux plages sont connectées, fusionner leurs groupes avec
#    Union-Find. La fonction interne find() recherche le représentant
#    de chaque groupe et utilise la compression de chemin pour accélérer
#    les recherches.
#
# 5. ATTRIBUTION DES ÉTIQUETTES :
#    Identifier les groupes finaux et attribuer une étiquette différente
#    à chaque composante connexe.
#
# 6. CALCUL DES CARACTÉRISTIQUES GÉOMÉTRIQUES :
#    Pour chaque composante, calculer :
#    - L'aire : nombre total de pixels appartenant à l'objet.
#    - Le centroïde (cx, cy) : centre géométrique de l'objet.
#    - La boîte englobante (x0, y0, x1, y1) : limites de l'objet.
#    - top_x : position horizontale moyenne de la partie supérieure.
#
# 7. STOCKAGE ET RETOUR DES RÉSULTATS :
#    Enregistrer les plages et leurs étiquettes dans l'objet Components,
#    puis retourner cet objet contenant toutes les informations calculées.
#
# PARAMÈTRES :
#    mask         : masque binaire à analyser (True = objet, False = fond).
#    connectivity : type de voisinage utilisé (4 ou 8).
#
# VALEUR RETOURNÉE :
#    Un objet Components contenant le nombre de composantes détectées,
#    leurs aires, leurs centroïdes, leurs boîtes englobantes et leurs plages.
#
# INTÉRÊT DANS VISTRA :
#    Cette fonction transforme un masque binaire en informations
#    géométriques exploitables. Elle permet notamment de localiser le centre
#    d'une région détectée, information qui peut ensuite servir au suivi
#    de la position du marqueur.
#
# ============================================================================
    rows, starts, ends = find_runs(mask)
    n = len(rows)
    if n == 0:
        return Components(0)

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]   # path halving
            a = parent[a]
        return a

    h = mask.shape[0]
    row_start = np.searchsorted(rows, np.arange(h + 1)).tolist()
    st = starts.tolist()
    en = ends.tolist()
    tol = 1 if connectivity == 8 else 0
    for y in range(1, h):
        a0, a1 = row_start[y - 1], row_start[y]
        b0, b1 = row_start[y], row_start[y + 1]
        if a0 == a1 or b0 == b1:
            continue
        i, j = a0, b0
        while i < a1 and j < b1:
            if st[i] < en[j] + tol and st[j] < en[i] + tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if en[i] < en[j]:
                i += 1
            else:
                j += 1

    roots = np.array([find(k) for k in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    k = int(lab.max()) + 1
    length = (ends - starts).astype(np.float64)
    mid = (starts + ends - 1) * 0.5            # mean x of the run

    c = Components(k)
    c.area = np.bincount(lab, weights=length, minlength=k)
    c.cx = np.bincount(lab, weights=mid * length, minlength=k) / c.area
    c.cy = np.bincount(lab, weights=rows * length, minlength=k) / c.area
    c.x0 = np.full(k, np.iinfo(np.int64).max)
    c.y0 = np.full(k, np.iinfo(np.int64).max)
    c.x1 = np.full(k, -1)
    c.y1 = np.full(k, -1)
    np.minimum.at(c.x0, lab, starts)
    np.maximum.at(c.x1, lab, ends - 1)
    np.minimum.at(c.y0, lab, rows)
    np.maximum.at(c.y1, lab, rows)
    # topmost point: mean x of the runs lying on the first row of the blob
    top = rows == c.y0[lab]
    wsum = np.bincount(lab[top], weights=length[top], minlength=k)
    c.top_x = np.bincount(lab[top], weights=(mid * length)[top],
                          minlength=k) / np.maximum(wsum, 1)
    c.runs = (rows, starts, ends, lab)
    return c


def label_image(shape, comps):
    """Paint component labels (1..n, 0 = background). For display/tests."""
    lab_img = np.zeros(shape[:2], np.int32)
    if comps.n == 0:
        return lab_img
    rows, starts, ends, lab = comps.runs
    for r, s, e, l in zip(rows, starts, ends, lab):
        lab_img[r, s:e] = l + 1
    return lab_img
