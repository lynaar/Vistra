"""
filters.py - Temporal smoothing of the pointer position.

Two filters are available (config.json, "filter": {"type": ...}):
  * "kalman"  (default) - constant-velocity Kalman filter, see KalmanFilter2D
  * "one_euro"          - adaptive low-pass filter, see OneEuroFilter

One Euro filter (Casiez, Roussel & Vogel, CHI 2012): an exponential low-pass
filter whose cut-off frequency increases with the speed of the signal.
    * slow movements  -> low cut-off -> strong smoothing (no jitter)
    * fast movements  -> high cut-off -> little lag
"""
import math

import numpy as np
import time


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff) #déterminer le niveau de lissage.
    return 1.0 / (1.0 + tau / dt)
"""- Alpha proche de 1 : on suit davantage la nouvelle mesure.
- Alpha proche de 0 : on conserve davantage l'ancienne position."""

#il ajuste son comportement selon la vitesse du mouvement.
#  - Si ton doigt bouge très lentement, le curseur doit éviter les petites vibrations.
#  - Si ton doigt bouge rapidement, le curseur doit suivre sans prendre trop de retard.
class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff = min_cutoff # Lissage minimal de la position.
        self.beta = beta #Influence de la vitesse sur le lissage.
        self.d_cutoff = d_cutoff #Lissage de la vitesse estimée.
        self.reset()

    def reset(self):
        self.x_prev = None #dernier position filtre
        self.dx_prev = 0.0 #derniere vitesse filtre
        self.t_prev = None #derniere instant mesure

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3) #Calcul du temps écoulé
        dx = (x - self.x_prev) / dt #vitesse approximative
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class KalmanFilter2D:
    """Constant-velocity Kalman filter for the 2-D pointer (NumPy only).

    State      s = [x, y, vx, vy]^T      (position in screen pixels, velocity in px/s)
    Model      s_k = F s_(k-1) + w       F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
               w ~ N(0, Q): random acceleration of standard deviation q (px/s^2),
               q reduced down to 15 % when the hand is still (adaptive)
               Q = q^2 G G^T,  G = [[dt^2/2, 0], [0, dt^2/2], [dt, 0], [0, dt]]
    Measure    z_k = H s_k + v           H = [[1,0,0,0],[0,1,0,0]]
               v ~ N(0, R), R = r^2 I    (r = detection noise in px)

    predict :  s = F s                   P = F P F^T + Q
    correct :  K = P H^T (H P H^T + R)^-1
               s = s + K (z - H s)       P = (I - K H) P

    Compared with a plain low-pass filter, the velocity in the state lets the
    filter follow a moving hand with little lag, and the cursor keeps moving
    smoothly for a few frames when the hand is briefly not detected
    (prediction only). Gating: a measurement more than `jump` px away from
    the prediction re-initialises the filter (no slow slide across the screen).
    """
    #pos final = initial position + vitesse * temps
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float) #recupere les deux premières colonnes de la matrice d'état s pour obtenir la position (x, y) du curseur sur l'écran.

    def __init__(self, q=4000.0, r=6.0, max_predict=0.25, jump=150.0, v_ref=400.0):
        self.jump = float(jump)                   # innovation gate (px)
        self.v_ref = float(v_ref)                 # speed (px/s) at which q is fully used
        self.q = float(q)
        self.r = float(r)
        self.max_predict = float(max_predict)     # seconds of prediction without measurement
        self.reset()

    def reset(self):
        self.s = None
        self.P = None
        self.t = None
        self.t_meas = None

    def _predict(self, t):
        dt = min(max(t - self.t, 1e-3), 0.2)
        F = np.eye(4) #matrice de transition d'état
        F[0, 2] = F[1, 3] = dt # dt = temps écoulé depuis la dernière mise à jour de l'état. La matrice F est utilisée pour prédire la nouvelle position du curseur en fonction de sa position précédente et de sa vitesse.
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]]) #represente l'incertitude dans la prédiction de la position du curseur due à l'accélération aléatoire de la main. Elle est utilisée pour calculer la matrice de covariance Q, qui est ensuite utilisée pour mettre à jour la covariance de l'état P.
        # adaptive process noise: a still hand gets strong smoothing (no jitter),
        # a moving hand the full q (no lag) - same idea as the One Euro filter
        speed = float(np.hypot(self.s[2], self.s[3])) # vitesse estimée
        q = self.q * min(1.0, max(0.15, speed / self.v_ref)) # bruit de processus adaptatif
        Q = (q ** 2) * (G @ G.T)
        self.s = F @ self.s #calcul le nouvel etat predit
        self.P = F @ self.P @ F.T + Q #calcul la nouvelle covariance de l'état predit
        self.t = t


#Mesure de la camera-->tableau blanc-->ecran projete
    def update(self, x, y, t):
        """New measurement (x, y) at time t -> filtered (x, y)."""
        z = np.array([x, y], float) #vecteur de mesure
        if self.s is None:
            self.s = np.array([x, y, 0.0, 0.0])
            self.P = np.diag([self.r ** 2, self.r ** 2, 500.0 ** 2, 500.0 ** 2])
            self.t = self.t_meas = t
            return x, y
        self._predict(t)
        if np.hypot(*(z - self.s[:2])) > self.jump: #protection contre les fuasses detection (jump gate)
            # innovation far too large (hand re-detected elsewhere, or a jump):
            # restart the filter on the measurement instead of sliding to it
            self.s = np.array([x, y, 0.0, 0.0])
            self.P = np.diag([self.r ** 2, self.r ** 2, 
                              500.0 ** 2, 500.0 ** 2])
            self.t_meas = t
            return x, y
        R = np.eye(2) * self.r ** 2 #confiance de la camera   plus r est grand  moins le filtre fait confiance à la mesure de la caméra et plus il lisse le mouvement du curseur.
        S = self.H @ self.P @ self.H.T + R  #insertitude prediction et camera
        K = self.P @ self.H.T @ np.linalg.inv(S) #corrige  k eleve camera fiable , k faible camera bruitee
        self.s = self.s + K @ (z - self.H @ self.s)
        self.P = (np.eye(4) - K @ self.H) @ self.P #mise a jour 
        self.t_meas = t
        return float(self.s[0]), float(self.s[1])

    def extrapolate(self, t, horizon=0.12):
        """Position at time t from the last estimate and its velocity, WITHOUT
        changing the filter (used to draw the cursor between two detections)."""
        if self.s is None:
            return None
        dt = min(max(t - self.t, 0.0), horizon)
        return float(self.s[0] + self.s[2] * dt), float(self.s[1] + self.s[3] * dt)

    def predict(self, t):
        """No measurement this frame: extrapolate with the velocity (for a
        short time only), then the cursor stops."""
        if self.s is None:
            return None
        if t - self.t_meas <= self.max_predict:
            self._predict(t)
        else:
            self.s[2:] = 0.0
        return float(self.s[0]), float(self.s[1])


class Pointer2D:
    """Filtered 2-D pointer with a tracking status.

    filter type "kalman" (default): constant-velocity Kalman filter; between
    two detections the cursor is extrapolated with the estimated velocity
    (coast), so it moves smoothly even when the detection is slower than the
    display. "one_euro": the previous adaptive low-pass filter."""

    def __init__(self, fcfg):
        self.kind = fcfg.get("type", "kalman")
        self.deadzone = float(fcfg.get("deadzone_px", 12.0))   # anti-jitter zone (screen px)
        self.coast_min_speed = 120.0                           # no prediction below this (px/s)
        self.fx_ = self.fy_ = 0.0                              # filtered (not yet displayed)
        self.kf = KalmanFilter2D(fcfg.get("kalman_q", 4000.0), fcfg.get("kalman_r", 6.0))
        self.fx = OneEuroFilter(fcfg["min_cutoff"], fcfg["beta"], fcfg["d_cutoff"])
        self.fy = OneEuroFilter(fcfg["min_cutoff"], fcfg["beta"], fcfg["d_cutoff"])
        self.x = self.y = 0.0
        self.raw = None           # unfiltered screen position
        self.visible = False
        self.tracked = False      # True while the hand is tracked
        self.status = "none"      # "tracking", "holding", "lost", "mouse", "none"
        self.t_fresh = -1e9       # time of the last fresh measurement

    def _reset_filters(self): #initialise les filtres pour le pointeur
        self.kf.reset()
        self.fx.reset()
        self.fy.reset()

    def update(self, x, y, t, status="tracking", direct=False):
        self.raw = (x, y)
        if direct:                       # mouse: no smoothing needed
            self._reset_filters()
            self.x, self.y = x, y
        elif self.kind == "kalman":
            self._show(*self.kf.update(x, y, t), first=not self.visible)
        else:
            self._show(self.fx(x, t), self.fy(y, t), first=not self.visible)
        self.visible = True
        self.tracked = True
        self.status = status
        self.t_fresh = time.perf_counter()

    def coast(self, t): #le déplacement intermédiaire du curseu
        """No new detection this frame: move the cursor with the Kalman
        velocity (at most 0.12 s ahead of the last measurement)."""
        if self.kind == "kalman" and self.visible and self.status == "tracking" and self.kf.s is not None:
            if float(np.hypot(self.kf.s[2], self.kf.s[3])) < self.coast_min_speed:
                return                       # (almost) still hand: no prediction, no wobble
            p = self.kf.extrapolate(t, horizon=0.12)
            if p is not None:
                self._show(*p)

    def hold(self, t=None): #Gérer cette perte temporaire au niveau du pointeur
        """Detection briefly missing: the Kalman filter predicts the position."""
        self.tracked = False
        self.status = "holding"
        if self.kind == "kalman" and t is not None:
            p = self.kf.predict(t)
            if p is not None:
                self._show(*p)

    def _show(self, fx, fy, first=False):
        """Displayed cursor with a dead zone: it does not move while the
        filtered position stays within `deadzone` px of it (no micro-jitter);
        beyond, it follows, keeping at most `deadzone` px of offset, which
        disappears as soon as the hand slows down."""
        self.fx_, self.fy_ = fx, fy
        if first or self.deadzone <= 0:
            self.x, self.y = fx, fy
            return
        dx, dy = fx - self.x, fy - self.y
        d = math.hypot(dx, dy)
        if d > self.deadzone:
            k = (d - self.deadzone) / d
            self.x += dx * k
            self.y += dy * k

    def lose(self):
        self.visible = False
        self.tracked = False
        self.status = "lost"
        self._reset_filters()

    @property
    def gap(self):
        """Seconds since the last fresh measurement (0 while tracking well)."""
        return time.perf_counter() - self.t_fresh

    @property
    def pos(self):
        return (self.x, self.y) if self.visible else None


class StrokeGuard: #il sauvgarde la  last position du pointeur 
    """Keeps pen strokes continuous when tracking is imperfect.

    A camera misses the finger now and then (motion blur, reflections, the
    hand leaving the image for an instant). Ending the stroke at each miss
    cuts the writing into pieces. Instead:
      * a short loss (< GRACE seconds) does NOT end the stroke: when the finger
        is found again the stroke simply continues (straight link over the gap);
      * a long loss, leaving the page, or a big jump after a pause (the finger
        re-appeared somewhere else) ends the stroke, so no long false line.
    Usage in a screen's update():  see ink_step().
    """
    GRACE = 0.7        # seconds of tolerated loss
    JUMP_PX = 220      # a jump larger than this after a pause = new stroke
    PAUSE = 0.3        # ... a pause is a gap longer than this (seconds)

    def __init__(self):
        self.last = None
        self.t = 0.0

    def reset(self):
        self.last = None

    def is_jump(self, x, y, now):
        if self.last is None:
            return False
        return (now - self.t > self.PAUSE and
                math.hypot(x - self.last[0], y - self.last[1]) > self.JUMP_PX)

    def note(self, x, y, now):
        self.last, self.t = (x, y), now

    def should_end(self, pointer, inside):
        """True when the open stroke must be closed."""
        if pointer.tracked:
            return not inside               # finger left the drawing area
        return pointer.gap > self.GRACE     # lost for too long


"""Critère	                                      Kalman	                       One Euro
Réduction du tremblement	                      Oui	                            Oui
Utilise la vitesse	                             Oui, dans l'état	            Oui, pour adapter le lissage
Prédiction du mouvement	                         Oui	                        Non, pas nativement
Continue pendant une courte perte de détection	Oui, avec predict()	            Non, pas nativement
Modélise l'incertitude	                         Oui	                                Non
Complexité	                                    Plus élevée	                           Plus simple"""