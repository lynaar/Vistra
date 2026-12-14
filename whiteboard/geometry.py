"""
geometry.py - Projective geometry (homography) implemented with NumPy.

A plane-to-plane perspective mapping (camera image -> whiteboard plane) is a
homography H (3x3, 8 degrees of freedom):

        [X]       [x]
    s * [Y] = H * [y]          (x, y): image pixel, (X, Y): board (mm)
        [1]       [1]

H is estimated with the normalised Direct Linear Transform (Hartley):
each correspondence gives two linear equations in the 9 entries of H,
the system A h = 0 is solved in the least-squares sense with an SVD
(h = right singular vector of the smallest singular value).
Only np.linalg (SVD / inverse) is used - no cv2.findHomography.
"""
import numpy as np


def to_homogeneous(pts): #coordonnées homogènes pour les points (x, y) en (x, y, 1)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H, pts):
    """Map an (N,2) array of points through H (with perspective division)."""
    p = to_homogeneous(pts) @ np.asarray(H).T
    w = p[:, 2:3] #recupere la derniere colonne de la matrice p
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return p[:, :2] / w #en divise les deux premières colonnes de la matrice p par la dernière colonne w pour obtenir les coordonnées cartésiennes (x, y) après l'application de l'homographie H.


def _normalisation_matrix(pts):
    """Similarity T moving the centroid to the origin and scaling so that the
    mean distance to the origin is sqrt(2). Improves numerical conditioning
    (pixel coordinates ~ 500 would otherwise dominate the '1' terms)."""
    c = pts.mean(axis=0) #calcul le centre des points
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean() #calcul la distance moyenne entre les points et le centre
    s = np.sqrt(2.0) / max(d, 1e-12)  
    return np.array([[s, 0, -s * c[0]], #translation et mise à l'échelle pour centrer les points autour de l'origine et les normaliser. La matrice de transformation est utilisée pour améliorer la condition numérique lors du calcul de l'homographie.
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def homography_dlt(src, dst): #direct linear transform (DLT) algorithm for estimating a homography from point correspondences
    """Estimate H such that dst ~ H * src from N >= 4 correspondences."""
    src = np.asarray(src, np.float64).reshape(-1, 2) #x,y coordinates of the source points in the camera image
    dst = np.asarray(dst, np.float64).reshape(-1, 2) #coordonnées x,y des points de destination sur le tableau blanc en millimètres
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 point correspondences")
    Ts = _normalisation_matrix(src) #matrice camera
    Td = _normalisation_matrix(dst) #matrice tableau blanc mm
    ps = apply_homography(Ts, src) 
    pd = apply_homography(Td, dst)

    A = []
    for (x, y), (u, v) in zip(ps, pd):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts          # de-normalisation
    return H / H[2, 2]


def reprojection_errors(H, src, dst):#Vérifier la qualité de l'homographie
    """Euclidean distance between H*src and dst for every point."""#distance euclidienne
    return np.sqrt(((apply_homography(H, src) - np.asarray(dst)) ** 2).sum(axis=1))


def is_convex_quad(pts): #vérifier si les quatre points forment un quadrilatère convexe.
    """True if the 4 points (in order) form a convex, non-degenerate
    quadrilateral - used to reject wrong corner clicks."""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    cross = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    cross = np.array(cross)
    return bool(np.all(cross > 1e-6) or np.all(cross < -1e-6)) #True si tous les produits croisés sont positifs ou tous négatifs, ce qui indique que les points forment un quadrilatère convexe.


def polygon_area(pts): #formule lacet
    p = np.asarray(pts, np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ----------------------------------------------------------------------
# Les transformations géométriques classiques
# ----------------------------------------------------------------------
def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]]) #x' = x + tx, y' = y + ty, z' = z

# ----------------------------------------------------------------------
# r =[ cos(a) -sin(a) tx]   [x]
#   [ sin(a)  cos(a) ty] * [y]
#   [ 0       0      1 ]   [1]
def rotation(angle_deg):
    """Rotation about the origin. In image coordinates (y downwards) a
    positive angle turns clockwise on the screen."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def scaling(k): #Agrandit ou réduit les coordonnées.
    return np.array([[k, 0, 0], [0, k, 0], [0, 0, 1.0]]) #x' = k * x, y' = k * y, z' = z


def about_point(M, cx, cy):
    """Apply M around the point (cx, cy):  T(c) . M . T(-c)."""
    return translation(cx, cy) @ M @ translation(-cx, -cy)


#to_homogeneous	       > Ajoute la coordonnée homogène 1
#apply_homography	   > Applique une matrice à des points
#_normalisation_matrix > Centre et normalise les points
#homography_dlt	Calcule > l'homographie avec DLT et SVD
#reprojection_errors	>Mesure les erreurs de transformation
#is_convex_quad	       > Vérifie la convexité d'un quadrilatère
#polygon_area	       > Calcule l'aire d'un polygone
#translation	       > Construit une matrice de translation
#rotation	           > Construit une matrice de rotation
#scaling	           > Construit une matrice de mise à l'échelle
#about_point	       > Applique une transformation autour d'un point