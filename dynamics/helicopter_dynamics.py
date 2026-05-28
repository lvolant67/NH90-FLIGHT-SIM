"""
helicopter_dynamics.py — Dynamique corps rigide NH90 (axe vertical simplifié)
Modèle 1-DOF vertical + pitch pour la simulation de décollage/hover/montée.
IMPORTE depuis rotor_model.py : thrust_N, rpm_current
IMPORTE depuis environment.py : wind, air density
Les états (altitude, v_z, pitch) sont lus par flight_computer.py et IMU.py.
"""

import numpy as np                              # Calcul scientifique
from dynamics.rotor_model import RotorModel, G  # Rotor physique + gravité

# ── Paramètres de masse NH90 (données publiques) ─────────────────────────────
MTOW          = 11000.0   # Masse maximale au décollage [kg] — NH90 TTH
EMPTY_MASS    = 6400.0    # Masse à vide [kg]
FUEL_MASS     = 1500.0    # Masse carburant nominal [kg]
INITIAL_MASS  = EMPTY_MASS + FUEL_MASS   # Masse de départ simulée [kg] ≈ 7 900 kg

# ── Paramètres aérodynamiques fuselage ───────────────────────────────────────
DRAG_COEFF_FUSELAGE = 0.4    # Cx fuselage hélicoptère (trainée)
FRONTAL_AREA        = 6.5    # Surface frontale de référence [m²]

# ── Paramètres de pitch ───────────────────────────────────────────────────────
INERTIA_PITCH   = 15000.0    # Inertie de tangage Iyy [kg·m²] (estimée NH90)
MAX_PITCH_ANGLE = 30.0       # Débattement maximal [°]
PITCH_DAMPING   = 500.0      # Amortissement aérodynamique en tangage [N·m·s/rad]

class HelicopterDynamics:
    """
    Intègre les équations du mouvement (Newton-Euler axe vertical + tangage).
    Les forces proviennent du RotorModel et de l'environnement.
    """

    def __init__(self):
        # ── Instanciation du modèle rotor (lien physique direct) ──────────────
        self.rotor        = RotorModel()      # Rotor NH90 — LIEN vers rotor_model.py

        # ── États du corps rigide ─────────────────────────────────────────────
        self.altitude     = 0.0              # Altitude MSL [m]
        self.v_vertical   = 0.0              # Vitesse verticale [m/s] (positive = montée)
        self.a_vertical   = 0.0              # Accélération verticale [m/s²]
        self.pitch_angle  = 0.0              # Angle de tangage [°] (positif = nez haut)
        self.pitch_rate   = 0.0             # Vitesse angulaire de tangage [°/s]

        # ── Masse courante (diminue avec consommation de carburant) ───────────
        self.mass         = INITIAL_MASS     # Masse courante [kg]
        self.fuel_flow    = 0.35             # Débit carburant [kg/s] à plein gaz

        # ── Compteurs de temps ─────────────────────────────────────────────────
        self.time         = 0.0              # Temps de simulation [s]

        # ── Historique pour liaison avec d'autres modules ─────────────────────
        self.rotor_data   = {}               # Dict résultats rotor — partagé vers IMU, cockpit

    # ── Pas principal d'intégration ───────────────────────────────────────────
    def update(self, dt: float, collective_cmd: float, rpm_cmd: float,
               cyclic_pitch: float = 0.0, wind_vector: np.ndarray = None) -> dict:
        """
        Avance la simulation d'un pas dt.

        Paramètres
        ----------
        dt             : pas de temps [s]
        collective_cmd : consigne pas collectif [°]
        rpm_cmd        : consigne régime rotor [tr/min]
        cyclic_pitch   : commande cyclique longitudinale [°] → tangage
        wind_vector    : vecteur vent [vx, vy, vz] en m/s (None = calme)

        Retour
        ------
        dict complet des états — partagé avec flight_computer, IMU, cockpit
        """

        # 1. Mise à jour du rotor — LIEN physique avec rotor_model.py
        self.rotor_data = self.rotor.update(
            dt           = dt,
            collective_cmd = collective_cmd,
            rpm_cmd      = rpm_cmd,
            altitude     = self.altitude,      # Densité air à l'altitude courante
            vertical_speed = self.v_vertical   # Correction momentum (montée/descente)
        )
        thrust_N = self.rotor_data["thrust"]   # Poussée actuelle [N] — venue du rotor

        # 2. Force de pesanteur
        weight_N = self.mass * G               # W = m·g [N]

        # 3. Traînée aérodynamique verticale (fuselage dans flux induit)
        rho       = 1.225 * np.exp(-self.altitude / 8500.0)  # Densité simplifiée
        drag_sign = np.sign(self.v_vertical) if self.v_vertical != 0 else 0.0
        drag_N    = 0.5 * rho * DRAG_COEFF_FUSELAGE * FRONTAL_AREA \
                    * self.v_vertical**2 * drag_sign          # Traînée [N]

        # 4. Composante verticale de la poussée (correction par l'angle de pitch)
        pitch_rad  = np.radians(self.pitch_angle)             # Pitch en radians
        thrust_z   = thrust_N * np.cos(pitch_rad)             # Composante verticale de T

        # 5. Somme des forces verticales → accélération Newton F=ma
        F_net          = thrust_z - weight_N - drag_N         # Force nette [N]
        self.a_vertical = F_net / self.mass                   # a = F/m [m/s²]

        # 6. Clamp de l'accélération pour éviter instabilités numériques
        self.a_vertical = np.clip(self.a_vertical, -50.0, 50.0)

        # 7. Intégration Euler semi-implicite (plus stable que Euler explicite)
        self.v_vertical += self.a_vertical * dt              # v += a·dt
        self.v_vertical  = np.clip(self.v_vertical, -30.0, 30.0)  # Limite physique
        self.altitude   += self.v_vertical * dt              # z += v·dt
        self.altitude    = max(0.0, self.altitude)            # Ne peut pas aller sous le sol

        # 8. Dynamique de tangage (commande cyclique longitudinale)
        #    Moment de tangage = (force cyclique) × bras de levier rotor
        moment_pitch    = cyclic_pitch * 8000.0              # Gain cyclique [N·m/°]
        damp_pitch      = -PITCH_DAMPING * np.radians(self.pitch_rate)  # Amortissement
        alpha_pitch     = (moment_pitch + damp_pitch) / INERTIA_PITCH   # α = M/I [rad/s²]
        self.pitch_rate += np.degrees(alpha_pitch) * dt      # Intégration taux
        self.pitch_angle += self.pitch_rate * dt             # Intégration angle
        self.pitch_angle  = float(np.clip(self.pitch_angle,
                                           -MAX_PITCH_ANGLE, MAX_PITCH_ANGLE))

        # 9. Consommation de carburant (proportionnelle à la puissance moteur)
        power_norm      = self.rotor_data["power"] / 2e6    # Normalisation (2 MW max)
        fuel_consumed   = self.fuel_flow * power_norm * dt   # [kg]
        self.mass       = max(EMPTY_MASS, self.mass - fuel_consumed)  # Masse décroît

        # 10. Avance du temps
        self.time += dt

        # 11. Construction du dictionnaire d'état partagé avec tous les modules
        state = {
            # ── États cinématiques (lus par IMU.py, flight_computer.py) ──────
            "altitude":       self.altitude,       # [m]
            "v_vertical":     self.v_vertical,     # [m/s]
            "a_vertical":     self.a_vertical,     # [m/s²]
            "pitch_angle":    self.pitch_angle,    # [°]
            "pitch_rate":     self.pitch_rate,     # [°/s]
            # ── Données rotor (lues par cockpit_display.py, can_bus.py) ──────
            "thrust":         thrust_N,            # [N]
            "rotor_rpm":      self.rotor_data["rpm"],        # [tr/min]
            "rotor_power_kW": self.rotor_data["power"] / 1000.0,  # [kW]
            "collective":     self.rotor_data["collective"],  # [°]
            "tip_speed":      self.rotor_data["tip_speed"],  # [m/s]
            # ── Informations aéronef ─────────────────────────────────────────
            "mass":           self.mass,           # [kg]
            "time":           self.time,            # [s]
            "on_ground":      self.altitude < 0.05, # Booléen sol
        }

        return state
