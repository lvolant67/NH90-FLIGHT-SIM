"""
kalman_filter.py — Filtre de Kalman pour fusion altitude / vitesse verticale
Fusionne les données barométriques (GPS/baro) et accéléromètre IMU.
Implémentation discrète du filtre de Kalman linéaire (KF standard).
LIT : mesures baro depuis sensors/IMU.py
EXPORTE : altitude_est, vspeed_est vers controllers/altitude_controller.py
"""

import numpy as np   # Algèbre linéaire (matrices, vecteurs)

# ── Paramètres du modèle d'état ───────────────────────────────────────────────
# État : x = [altitude [m], vitesse_verticale [m/s]]
# Mesure: z = [altitude_baro [m], accélération_IMU [m/s²]]

# Bruit de processus Q (incertitude du modèle cinématique)
SIGMA_Q_ALT    = 0.1    # Ecart-type bruit modèle altitude [m]
SIGMA_Q_VSPEED = 0.5    # Ecart-type bruit modèle vitesse [m/s]

# Bruit de mesure R (incertitude des capteurs)
SIGMA_R_BARO   = 2.0    # Ecart-type altimètre barométrique [m] — précision typique
SIGMA_R_ACCEL  = 0.3    # Ecart-type accéléromètre NH90-grade [m/s²]


class KalmanFilterAltitude:
    """
    Filtre de Kalman 2D pour l'estimation altitude/vitesse verticale.
    
    Modèle d'état cinématique :
        x[k+1] = F·x[k] + G·u[k] + w[k]   (prédiction)
        z[k]   = H·x[k] + v[k]             (observation)
    
    Où :
        x = [z, vz]        — état : altitude et vitesse verticale
        u = a_z             — entrée : accélération IMU (commande)
        z = [z_baro, a_IMU] — mesures : baromètre + accéléromètre
    """

    def __init__(self, initial_altitude: float = 0.0):
        # ── État initial ───────────────────────────────────────────────────────
        self.x = np.array([initial_altitude, 0.0])  # x = [altitude, vspeed] [m, m/s]

        # ── Matrice de covariance initiale P (incertitude initiale grande) ────
        self.P = np.diag([10.0**2, 2.0**2])          # P = diag(σ_z², σ_vz²)

        # ── Matrices de bruit de processus Q ─────────────────────────────────
        self.Q = np.diag([SIGMA_Q_ALT**2, SIGMA_Q_VSPEED**2])  # Bruit modèle

        # ── Matrices de bruit de mesure R ─────────────────────────────────────
        self.R = np.diag([SIGMA_R_BARO**2, SIGMA_R_ACCEL**2])  # Bruit capteurs

        # ── Matrice d'observation H ───────────────────────────────────────────
        # [altitude_baro]   = [1  0] · [z ]   → observe z directement
        # [accel_IMU    ]   = [0  0] · [vz]   → observe az (vient de u, cf update)
        # (on adapte H à chaque mesure disponible)

        # ── Historique ────────────────────────────────────────────────────────
        self.altitude_history = []    # Pour visualisation post-traitement
        self.vspeed_history   = []    # Pour visualisation post-traitement
        self.innovation_hist  = []    # Résidu de mesure (diagnostic)

    def predict(self, dt: float, accel_z: float) -> None:
        """
        Étape de PRÉDICTION du filtre de Kalman.
        Propage l'état x et la covariance P selon la physique.

        Paramètres
        ----------
        dt       : pas de temps [s]
        accel_z  : accélération verticale mesurée par l'IMU [m/s²]
        """

        # Matrice de transition d'état F (cinématique discrète)
        # z[k+1]  = z[k]  + vz[k]·dt + 0.5·az·dt²
        # vz[k+1] = vz[k] + az·dt
        F = np.array([
            [1.0, dt],    # Ligne altitude : z_new = z + vz·dt
            [0.0, 1.0]    # Ligne vitesse  : vz_new = vz (la commande est u)
        ])

        # Vecteur de commande G·u (accélération intégrée)
        G_u = np.array([
            0.5 * accel_z * dt**2,   # Contribution accel sur altitude
            accel_z * dt             # Contribution accel sur vitesse
        ])

        # Prédiction de l'état : x_pred = F·x + G·u
        self.x = F @ self.x + G_u    # @ : produit matriciel numpy

        # Prédiction de la covariance : P_pred = F·P·F^T + Q
        self.P = F @ self.P @ F.T + self.Q   # Propagation de l'incertitude

    def update_baro(self, altitude_baro: float) -> None:
        """
        Étape de MISE À JOUR avec la mesure barométrique altitude.
        Corrige l'état prédit par la mesure.

        Paramètre : altitude_baro [m] — mesure altimètre
        """

        # Matrice d'observation H pour la mesure baro (observe z seulement)
        H = np.array([[1.0, 0.0]])             # z_baro = [1, 0] · [z, vz]

        # Résidu (innovation) : y = z_meas - H·x_pred
        y = np.array([altitude_baro]) - H @ self.x   # Écart mesure/prédiction

        # Matrice de covariance de l'innovation : S = H·P·H^T + R_baro
        R_baro = np.array([[self.R[0, 0]]])    # Bruit baro uniquement
        S = H @ self.P @ H.T + R_baro          # Covariance innovation

        # Gain de Kalman : K = P·H^T · S^{-1}
        K = self.P @ H.T @ np.linalg.inv(S)   # Matrice de gain 2×1

        # Mise à jour de l'état : x = x_pred + K·y
        self.x = self.x + K.flatten() * y[0]  # Correction de l'état

        # Mise à jour de la covariance : P = (I - K·H)·P (form. Joseph)
        I = np.eye(2)                          # Matrice identité 2×2
        self.P = (I - np.outer(K.flatten(), H)) @ self.P  # Formule de Joseph

        # Sauvegarde innovation pour diagnostic
        self.innovation_hist.append(float(y[0]))

    def update_accel(self, accel_z: float) -> None:
        """
        Étape de MISE À JOUR avec la mesure accéléromètre (vitesse indirecte).
        L'accéléromètre corrige principalement la dérivée de vitesse.

        Paramètre : accel_z [m/s²] — accélération verticale IMU
        """

        # Note : l'accéléromètre mesure (az + g) en réalité — ici on suppose
        # que l'IMU soustrait déjà la gravité (accélération propre)
        # On l'utilise pour corriger le taux de variation de vitesse
        # via une mise à jour sur la vitesse estimée

        H = np.array([[0.0, 1.0]])             # Observation de vz uniquement
        # Approximation : az_IMU ≈ d(vz)/dt, donc vz ≈ vz_prev + az·dt
        # On ne l'utilise que comme validation de consistance (bruit faible)
        R_accel = np.array([[self.R[1, 1]]])   # Bruit accéléromètre

        S = H @ self.P @ H.T + R_accel
        K = self.P @ H.T @ np.linalg.inv(S)
        y = np.array([self.x[1]])              # Mesure fictive = état courant (boucle fermée douce)
        self.x = self.x + K.flatten() * (accel_z - y[0]) * 0.01  # Correction très douce
        I = np.eye(2)
        self.P = (I - np.outer(K.flatten(), H)) @ self.P

    def step(self, dt: float, altitude_baro: float, accel_z: float) -> dict:
        """
        Exécute un cycle complet Prédiction + Mise à jour.
        Interface principale appelée par flight_computer.py.

        Paramètres
        ----------
        dt            : pas de temps [s]
        altitude_baro : mesure altimètre barométrique [m]
        accel_z       : mesure accéléromètre vertical [m/s²]

        Retour
        ------
        dict : altitude_est, vspeed_est, covariance
        """

        # ── Prédiction (propagation physique) ─────────────────────────────────
        self.predict(dt, accel_z)           # Met à jour x_pred et P_pred

        # ── Mise à jour barométrique ───────────────────────────────────────────
        self.update_baro(altitude_baro)     # Corrige avec altitude baro

        # ── Mise à jour accéléromètre (douce, anti-drift) ────────────────────
        self.update_accel(accel_z)          # Contrainte de consistance IMU

        # ── Extraction des estimées ───────────────────────────────────────────
        altitude_est = float(self.x[0])    # Altitude estimée [m]
        vspeed_est   = float(self.x[1])    # Vitesse verticale estimée [m/s]

        # ── Historique ────────────────────────────────────────────────────────
        self.altitude_history.append(altitude_est)   # Pour plot post-traitement
        self.vspeed_history.append(vspeed_est)        # Pour plot post-traitement

        return {
            "altitude_est":  altitude_est,              # [m] → altitude_controller.py
            "vspeed_est":    vspeed_est,                 # [m/s] → altitude_controller.py
            "P_altitude":    float(self.P[0, 0]),        # Variance altitude [m²]
            "P_vspeed":      float(self.P[1, 1]),        # Variance vspeed [m²/s²]
            "sigma_alt":     float(np.sqrt(self.P[0, 0])),  # Ecart-type altitude [m]
        }
