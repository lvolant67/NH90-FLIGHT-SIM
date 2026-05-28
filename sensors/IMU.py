"""
sensors/IMU.py — Modèle de centrale inertielle (IMU) embarquée NH90
Simule un IMU tactique de qualité militaire (Thales TOTEM / Sagem SIGMA grade).
Génère : accélération, vitesse angulaire avec bruit + biais + saturation.
LIT : a_vertical, pitch_rate depuis helicopter_dynamics.py (via state_dict)
EXPORTE : accel_z, pitch_rate vers kalman_filter.py et flight_computer.py
"""

import numpy as np       # Calcul numérique
import time as pytime    # Pour le timestamp (optionnel)

# ── Caractéristiques IMU (grade militaire light — NH90 TOTEM-class) ───────────
# Accéléromètre (axe Z vertical)
ACCEL_NOISE_SIGMA   = 0.02   # Ecart-type bruit blanc accéléromètre [m/s²]  (σ)
ACCEL_BIAS_DRIFT    = 0.001  # Dérive du biais par pas de temps [m/s²/s]
ACCEL_BIAS_MAX      = 0.1    # Biais maximum accumulé [m/s²]
ACCEL_RANGE         = 30.0   # Plage de mesure [±m/s²] — saturation

# Gyroscope (axe Y tangage)
GYRO_NOISE_SIGMA    = 0.05   # Ecart-type bruit gyroscope [°/s]
GYRO_BIAS_DRIFT     = 0.002  # Dérive biais gyroscope [°/s/s]
GYRO_BIAS_MAX       = 0.5    # Biais max gyroscope [°/s]
GYRO_RANGE          = 300.0  # Plage gyroscope [±°/s]

# Fréquence de mise à jour IMU
IMU_UPDATE_RATE_HZ  = 100.0  # 100 Hz — typique IMU embarqué


class IMU:
    """
    Modèle d'Unité de Mesure Inertielle pour l'hélicoptère NH90.
    Simule les imperfections réelles d'un IMU (bruit, biais, saturation).
    Les sorties sont utilisées par le filtre de Kalman pour l'estimation.
    """

    def __init__(self, seed: int = 42):
        """
        Paramètre : seed — graine aléatoire pour la reproductibilité des tests
        """
        self.rng = np.random.default_rng(seed)   # Générateur aléatoire reproductible

        # ── Biais courants (dérivent lentement dans le temps) ─────────────────
        self._accel_bias = 0.0    # Biais accéléromètre courant [m/s²]
        self._gyro_bias  = 0.0    # Biais gyroscope courant [°/s]

        # ── Mesures brutes courantes ───────────────────────────────────────────
        self.accel_z_raw      = 0.0   # Accélération verticale brute [m/s²]
        self.pitch_rate_raw   = 0.0   # Taux de tangage brut [°/s]
        self.accel_z_filtered = 0.0   # Accélération filtrée (passe-bas) [m/s²]

        # ── Filtre passe-bas interne IMU ──────────────────────────────────────
        self._lp_state_accel = 0.0   # État filtre accéléromètre
        self._lp_state_gyro  = 0.0   # État filtre gyroscope

        # ── Compteur de pas ────────────────────────────────────────────────────
        self.sample_count = 0         # Nombre de mises à jour effectuées

    def update(self, dt: float, true_accel_z: float,
               true_pitch_rate: float) -> dict:
        """
        Simule une mesure IMU à partir des vraies valeurs physiques.

        Paramètres
        ----------
        dt               : pas de temps [s]
        true_accel_z     : vraie accélération verticale (de helicopter_dynamics.py) [m/s²]
        true_pitch_rate  : vrai taux de tangage (de helicopter_dynamics.py) [°/s]

        Retour
        ------
        dict : accel_z, pitch_rate, (les mesures bruitées utilisables)
        """

        # 1. Mise à jour du biais de dérive accéléromètre (marche aléatoire)
        #    Processus de Wiener : biais += σ_drift · √dt · N(0,1)
        drift_accel     = ACCEL_BIAS_DRIFT * np.sqrt(dt) * self.rng.standard_normal()
        self._accel_bias = float(np.clip(
            self._accel_bias + drift_accel,
            -ACCEL_BIAS_MAX, ACCEL_BIAS_MAX))   # Biais borné par saturation

        # 2. Mise à jour du biais de dérive gyroscope
        drift_gyro       = GYRO_BIAS_DRIFT * np.sqrt(dt) * self.rng.standard_normal()
        self._gyro_bias  = float(np.clip(
            self._gyro_bias + drift_gyro,
            -GYRO_BIAS_MAX, GYRO_BIAS_MAX))      # Biais gyro borné

        # 3. Génération du bruit blanc gaussien accéléromètre
        noise_accel = ACCEL_NOISE_SIGMA * self.rng.standard_normal()   # N(0, σ_a)

        # 4. Mesure brute accéléromètre = vraie valeur + biais + bruit
        self.accel_z_raw = true_accel_z + self._accel_bias + noise_accel

        # 5. Saturation sur la plage de l'accéléromètre
        self.accel_z_raw = float(np.clip(self.accel_z_raw, -ACCEL_RANGE, ACCEL_RANGE))

        # 6. Filtre passe-bas interne de l'accéléromètre (anti-aliasing)
        #    fc = 40 Hz pour IMU 100 Hz (Nyquist OK)
        fc_accel  = 40.0                              # Fréquence de coupure [Hz]
        alpha_acc = 2.0 * np.pi * fc_accel * dt / \
                    (1.0 + 2.0 * np.pi * fc_accel * dt)  # Coefficient filtre
        self._lp_state_accel = (alpha_acc * self.accel_z_raw +
                                 (1.0 - alpha_acc) * self._lp_state_accel)
        self.accel_z_filtered = self._lp_state_accel   # Sortie filtrée

        # 7. Génération bruit gyroscope
        noise_gyro = GYRO_NOISE_SIGMA * self.rng.standard_normal()    # N(0, σ_g)

        # 8. Mesure brute gyroscope = vraie valeur + biais + bruit
        self.pitch_rate_raw = true_pitch_rate + self._gyro_bias + noise_gyro

        # 9. Saturation gyroscope
        self.pitch_rate_raw = float(np.clip(self.pitch_rate_raw,
                                             -GYRO_RANGE, GYRO_RANGE))

        # 10. Filtre gyroscope (fc = 50 Hz)
        fc_gyro   = 50.0
        alpha_gyro = 2.0 * np.pi * fc_gyro * dt / \
                     (1.0 + 2.0 * np.pi * fc_gyro * dt)
        self._lp_state_gyro = (alpha_gyro * self.pitch_rate_raw +
                                (1.0 - alpha_gyro) * self._lp_state_gyro)
        pitch_rate_filtered = self._lp_state_gyro    # Sortie gyro filtrée

        # 11. Incrément compteur
        self.sample_count += 1

        # 12. Retour du dictionnaire de mesures — lu par kalman_filter.py
        return {
            "accel_z":           self.accel_z_filtered,   # Accélération filtrée [m/s²]
            "accel_z_raw":       self.accel_z_raw,         # Brut (pour diagnostics)
            "pitch_rate":        pitch_rate_filtered,      # Taux de tangage [°/s]
            "accel_bias":        self._accel_bias,         # Biais courant [m/s²]
            "gyro_bias":         self._gyro_bias,          # Biais gyro [°/s]
            "sample_count":      self.sample_count,        # Numéro d'échantillon
        }

    @property
    def vertical_accel(self) -> float:
        """Accélération verticale filtrée [m/s²] — raccourci pour kalman_filter.py"""
        return float(self.accel_z_filtered)
