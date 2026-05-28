"""
altitude_controller.py — Contrôleur d'altitude à deux boucles (cascade)
Architecture : boucle externe altitude → consigne vitesse → boucle interne vitesse → collectif
Implémente le mode ALT HOLD du FCS (Flight Control System) NH90.
IMPORTE : PIDController depuis controllers/PID.py
COMMANDE : collective_cmd → helicopter_dynamics.py → rotor_model.py
"""

import numpy as np                               # Calcul numérique
from controllers.PID import PIDController         # PID générique (notre fichier PID.py)

# ── Limites physiques NH90 ────────────────────────────────────────────────────
COLLECTIVE_MIN     = 0.0    # Pas collectif minimum [°] — butée mécanique
COLLECTIVE_MAX     = 20.0   # Pas collectif maximum [°] — butée mécanique
COLLECTIVE_HOVER   = 8.5    # Collectif estimé pour hover à masse nominale [°]

# ── Limites de consigne intermédiaire ────────────────────────────────────────
VSPEED_MAX_CLIMB   = +8.0   # Vitesse verticale max montée [m/s]
VSPEED_MAX_DESCENT = -4.0   # Vitesse verticale max descente [m/s]

# ── Paramètre de lissage de la consigne altitude (rampe) ─────────────────────
ALTITUDE_RATE_LIMIT = 3.0   # Taux max de variation consigne altitude [m/s]


class AltitudeController:
    """
    Contrôleur cascade altitude / vitesse verticale.
    
    Boucle 1 (lente) : ALT_error → PID_alt → v_z_setpoint   (bande passante ~0.3 Hz)
    Boucle 2 (rapide): Vz_error  → PID_vz  → collective_cmd  (bande passante ~1.0 Hz)
    
    Cette architecture cascade est standard sur les FCS militaires modernes
    (conforme aux pratiques rencontrées sur le projet NH90 ETON).
    """

    def __init__(self):
        # ── PID boucle altitude (externe, lente) ─────────────────────────────
        # Kp=0.6 : gain modéré pour éviter dépassement
        # Ki=0.05 : correction de l'erreur statique en hover
        # Kd=0.3 : anticipation sur la vitesse verticale
        self.pid_altitude = PIDController(
            kp               = 0.6,
            ki               = 0.05,
            kd               = 0.3,
            output_min       = VSPEED_MAX_DESCENT,   # Limite consigne Vz [m/s]
            output_max       = VSPEED_MAX_CLIMB,
            derivative_filter_hz = 2.0,              # Filtre lent — boucle externe
            name             = "ALT"
        )

        # ── PID boucle vitesse verticale (interne, rapide) ────────────────────
        # Kp=1.5 : réaction rapide aux erreurs de vitesse
        # Ki=0.3 : correction de l'erreur statique de collectif
        # Kd=0.1 : amortissement des oscillations
        self.pid_vspeed = PIDController(
            kp               = 1.5,
            ki               = 0.3,
            kd               = 0.1,
            output_min       = COLLECTIVE_MIN,       # Limite collectif [°]
            output_max       = COLLECTIVE_MAX,
            derivative_filter_hz = 5.0,              # Filtre plus rapide — boucle interne
            name             = "VSPD"
        )

        # ── États du contrôleur ───────────────────────────────────────────────
        self.altitude_setpoint      = 0.0            # Consigne altitude [m]
        self.altitude_setpoint_smooth = 0.0          # Consigne lissée (rampe) [m]
        self.vspeed_setpoint        = 0.0            # Consigne vitesse verticale [m/s]
        self.collective_cmd         = COLLECTIVE_HOVER  # Sortie collectif [°]
        self.mode                   = "GROUND"       # Mode : GROUND / TAKEOFF / ALT_HOLD

    def set_altitude_target(self, altitude_m: float):
        """
        Définit la consigne d'altitude à atteindre.
        La consigne est lissée en rampe pour éviter les transitoires brusques.

        Paramètre : altitude_m [m] — altitude MSL cible
        """
        self.altitude_setpoint = float(altitude_m)   # Mémorise la consigne finale

    def update(self, dt: float, current_altitude: float,
               current_vspeed: float) -> float:
        """
        Calcule la commande de pas collectif pour atteindre l'altitude cible.

        Paramètres
        ----------
        dt                : pas de temps [s]
        current_altitude  : altitude mesurée (ou filtrée Kalman) [m]
        current_vspeed    : vitesse verticale mesurée [m/s]

        Retour
        ------
        collective_cmd [°] — commande vers helicopter_dynamics.py → rotor_model.py
        """

        # 1. Lissage de la consigne altitude par rate-limiter (rampe)
        #    Évite les sauts brusques de consigne qui provoquent des dépassements
        delta_alt  = self.altitude_setpoint - self.altitude_setpoint_smooth
        max_delta  = ALTITUDE_RATE_LIMIT * dt            # Variation max autorisée
        self.altitude_setpoint_smooth += float(          # Applique la rampe
            np.clip(delta_alt, -max_delta, max_delta))

        # 2. Boucle 1 — Altitude : erreur altitude → consigne Vz
        #    La sortie du PID altitude est une vitesse verticale désirée
        self.vspeed_setpoint = self.pid_altitude.update(
            setpoint    = self.altitude_setpoint_smooth,  # Consigne altitude [m]
            measurement = current_altitude,               # Altitude actuelle [m]
            dt          = dt
        )
        # Saturation de la consigne Vz (sécurité supplémentaire)
        self.vspeed_setpoint = float(
            np.clip(self.vspeed_setpoint, VSPEED_MAX_DESCENT, VSPEED_MAX_CLIMB))

        # 3. Boucle 2 — Vitesse verticale : erreur Vz → collectif
        #    Le collectif de référence est COLLECTIVE_HOVER (équilibre statique)
        #    Le PID ajoute une correction différentielle autour de ce point
        pid_output = self.pid_vspeed.update(
            setpoint    = self.vspeed_setpoint,   # Consigne Vz [m/s]
            measurement = current_vspeed,         # Vz actuelle [m/s]
            dt          = dt
        )

        # 4. Collectif final = collectif de trimm hover + correction PID
        #    Le terme COLLECTIVE_HOVER est le "feedforward" de l'équilibre
        self.collective_cmd = COLLECTIVE_HOVER + pid_output

        # 5. Saturation finale sur les butées mécaniques
        self.collective_cmd = float(
            np.clip(self.collective_cmd, COLLECTIVE_MIN, COLLECTIVE_MAX))

        # 6. Mise à jour du mode d'affichage
        if current_altitude < 0.5:
            self.mode = "GROUND"                          # Au sol
        elif abs(self.altitude_setpoint - current_altitude) > 1.0:
            self.mode = "CLIMBING" if current_vspeed > 0.1 else "DESCENDING"
        else:
            self.mode = "ALT_HOLD"                       # Hover stabilisé

        return self.collective_cmd                        # Commande vers rotor

    def reset(self):
        """Réinitialise les PIDs — à appeler lors d'un changement de mode."""
        self.pid_altitude.reset()   # Reset boucle altitude
        self.pid_vspeed.reset()     # Reset boucle vitesse
        self.altitude_setpoint_smooth = 0.0  # Reset rampe de consigne

    @property
    def status(self) -> dict:
        """Retourne l'état du contrôleur pour l'affichage cockpit."""
        return {
            "mode":                self.mode,
            "altitude_target":     self.altitude_setpoint,
            "vspeed_target":       self.vspeed_setpoint,
            "collective_cmd":      self.collective_cmd,
            "pid_alt_integral":    self.pid_altitude.integral_value,
            "pid_vspd_integral":   self.pid_vspeed.integral_value,
        }
