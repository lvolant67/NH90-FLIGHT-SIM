"""
pitch_controller.py — Contrôleur d'attitude de tangage (Pitch Hold / Attitude Hold)
Implémente le mode ATT HOLD du AFCS NH90 (4-axis Automatic Flight Control System).
IMPORTE : PIDController depuis controllers/PID.py
COMMANDE : cyclic_pitch_cmd → helicopter_dynamics.py
LIT : pitch_angle, pitch_rate depuis helicopter_dynamics.py (via flight_computer.py)
"""

import numpy as np                              # Calcul numérique
from controllers.PID import PIDController        # Régulateur PID de base

# ── Paramètres du contrôleur de tangage NH90 ─────────────────────────────────
PITCH_SETPOINT_DEFAULT = 0.0    # Attitude de tangage en hover [°] (assiette plate)
PITCH_LIMIT_DEG        = 15.0   # Limite d'attitude commandée [°] (sécurité vol stationnaire)
CYCLIC_LIMIT_DEG       = 10.0   # Débattement max cyclique longitudinal [°]

class PitchController:
    """
    Contrôleur cascade de tangage :
    Boucle externe (lente) : pitch_error → taux de tangage désiré
    Boucle interne (rapide): rate_error  → commande cyclique longitudinale
    
    Ce schéma cascade est identique aux AFCS modernes (Honeywell, Thales) utilisés
    sur les hélicoptères militaires dont le NH90.
    """

    def __init__(self):
        # ── PID boucle attitude (externe) — commande un taux de tangage ──────
        self.pid_attitude = PIDController(
            kp               = 2.0,    # Gain P : réaction à l'erreur d'attitude
            ki               = 0.1,    # Gain I : correction de l'erreur statique
            kd               = 0.5,    # Gain D : amortissement anticipatif
            output_min       = -15.0,  # Taux de tangage min [°/s]
            output_max       = +15.0,  # Taux de tangage max [°/s]
            derivative_filter_hz = 3.0,
            name             = "PITCH_ATT"
        )

        # ── PID boucle taux de tangage (interne) — commande le cyclique ──────
        self.pid_rate = PIDController(
            kp               = 0.5,    # Gain P : réponse rapide au taux
            ki               = 0.05,   # Gain I : faible pour éviter windup rapide
            kd               = 0.02,   # Gain D : très faible en boucle interne
            output_min       = -CYCLIC_LIMIT_DEG,   # Cyclique min [°]
            output_max       = +CYCLIC_LIMIT_DEG,   # Cyclique max [°]
            derivative_filter_hz = 8.0,              # Filtre haute fréquence
            name             = "PITCH_RATE"
        )

        # ── États ─────────────────────────────────────────────────────────────
        self.pitch_setpoint  = PITCH_SETPOINT_DEFAULT   # Consigne d'attitude [°]
        self.rate_setpoint   = 0.0                       # Consigne de taux [°/s]
        self.cyclic_cmd      = 0.0                       # Sortie cyclique [°]

    def set_pitch_target(self, pitch_deg: float):
        """
        Définit la consigne d'attitude de tangage.
        Sécurisée dans ±PITCH_LIMIT_DEG pour le vol stationnaire.
        """
        self.pitch_setpoint = float(
            np.clip(pitch_deg, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))  # Clamp sécurité

    def update(self, dt: float, current_pitch: float,
               current_pitch_rate: float) -> float:
        """
        Calcule la commande cyclique longitudinale.

        Paramètres
        ----------
        dt                  : pas de temps [s]
        current_pitch       : angle de tangage mesuré [°]
        current_pitch_rate  : taux de tangage mesuré [°/s]

        Retour
        ------
        cyclic_pitch_cmd [°] → helicopter_dynamics.py
        """

        # 1. Boucle externe — attitude → taux désiré
        self.rate_setpoint = self.pid_attitude.update(
            setpoint    = self.pitch_setpoint,   # Consigne attitude [°]
            measurement = current_pitch,         # Attitude mesurée [°]
            dt          = dt
        )

        # 2. Boucle interne — taux → cyclique
        self.cyclic_cmd = self.pid_rate.update(
            setpoint    = self.rate_setpoint,    # Consigne taux [°/s]
            measurement = current_pitch_rate,    # Taux mesuré [°/s]
            dt          = dt
        )

        return self.cyclic_cmd   # Commande cyclique → helicopter_dynamics.py

    def reset(self):
        """Réinitialise les deux boucles — changement de mode AFCS."""
        self.pid_attitude.reset()   # Reset attitude PID
        self.pid_rate.reset()       # Reset rate PID
