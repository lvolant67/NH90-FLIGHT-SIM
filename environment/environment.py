"""
environment.py — Modèle d'environnement atmosphérique pour la simulation NH90
Fournit : densité ISA, vent turbulent, effet de sol (Ground Effect).
Exporté vers : helicopter_dynamics.py, rotor_model.py, sensors/IMU.py
"""

import numpy as np          # Calcul numérique
import math                 # Fonctions mathématiques de base

# ── Constantes atmosphériques ISA (International Standard Atmosphere) ─────────
T0_ISA    = 288.15   # Température standard au niveau de la mer [K]
P0_ISA    = 101325.0 # Pression standard au niveau de la mer [Pa]
RHO0_ISA  = 1.225    # Densité standard au niveau de la mer [kg/m³]
L_LAPSE   = 0.0065   # Gradient thermique troposphère [K/m]
R_AIR     = 287.05   # Constante gaz air [J/(kg·K)]
G_CONST   = 9.80665  # Gravité standard [m/s²]

# ── Paramètres de turbulence atmosphérique (modèle Dryden simplifié) ─────────
TURBULENCE_INTENSITY_LOW  = 0.3   # Intensité σ_w basse altitude [m/s]
TURBULENCE_INTENSITY_HIGH = 1.2   # Intensité σ_w haute altitude [m/s]
TURBULENCE_SCALE          = 100.0 # Longueur d'échelle Dryden [m]

# ── Paramètre d'effet de sol (Ground Effect) ─────────────────────────────────
ROTOR_RADIUS_GE = 8.0    # Rayon rotor NH90 pour calcul IGE/OGE [m]


class Environment:
    """
    Modèle environnemental complet :
    - Atmosphère standard ISA avec variations
    - Vent moyen + rafales turbulentes (modèle Dryden)
    - Effet de sol (In-Ground Effect — IGE)
    """

    def __init__(self, wind_speed_ms: float = 0.0, wind_direction_deg: float = 0.0,
                 temperature_offset_K: float = 0.0):
        """
        Paramètres
        ----------
        wind_speed_ms       : vitesse vent moyen [m/s]
        wind_direction_deg  : direction vent [°] (0=Nord, 90=Est)
        temperature_offset_K: écart à l'ISA (ex. +20 K pour journée chaude)
        """
        self.wind_speed     = wind_speed_ms           # Vent moyen [m/s]
        self.wind_dir_rad   = np.radians(wind_direction_deg)  # Direction [rad]
        self.delta_T        = temperature_offset_K    # Écart température [K]

        # ── État interne du processus de turbulence (filtre Dryden) ──────────
        self._turb_state    = np.zeros(3)             # État filtre turbulence [u,v,w]
        self._turb_sigma    = TURBULENCE_INTENSITY_LOW  # Intensité courante

    def update(self, dt: float, altitude: float, airspeed: float = 0.0) -> dict:
        """
        Calcule les conditions atmosphériques au pas de temps courant.

        Paramètres
        ----------
        dt        : pas de temps [s]
        altitude  : altitude MSL [m]
        airspeed  : vitesse air TAS [m/s] (pour l'échelle Dryden)

        Retour
        ------
        dict : density, temperature, pressure, wind_vector, ground_effect_factor
        """

        # 1. Atmosphère standard ISA à l'altitude donnée
        density, temperature, pressure = self._isa(altitude)

        # 2. Turbulence atmosphérique (modèle Dryden linéarisé)
        wind_turb = self._dryden_turbulence(dt, altitude, max(airspeed, 10.0))

        # 3. Vent moyen décomposé en composantes [m/s]
        wind_mean = np.array([
            self.wind_speed * np.sin(self.wind_dir_rad),   # Composante Nord-Sud
            self.wind_speed * np.cos(self.wind_dir_rad),   # Composante Est-Ouest
            0.0                                             # Composante verticale ≈ 0
        ])

        # 4. Vent total = vent moyen + turbulence
        wind_total = wind_mean + wind_turb                 # Vecteur vent [m/s]

        # 5. Facteur d'effet de sol IGE (In-Ground Effect)
        #    Loi empirique : T_IGE / T_OGE = 1 / (1 - (R/4z)²)
        #    Valable pour z < 2R (hauteur < 2× rayon rotor)
        ige_factor = self._ground_effect(altitude)

        return {
            "density":            density,        # ρ [kg/m³]
            "temperature":        temperature,    # T [K]
            "pressure":           pressure,       # P [Pa]
            "wind_vector":        wind_total,     # [u,v,w] m/s
            "wind_turb":          wind_turb,      # Turbulence seule [m/s]
            "ground_effect":      ige_factor,     # Facteur IGE [sans dim, ≥1.0]
            "altitude":           altitude,       # Rappel altitude [m]
        }

    # ── Atmosphère ISA ────────────────────────────────────────────────────────
    def _isa(self, altitude_m: float) -> tuple:
        """
        Calcule (ρ, T, P) selon l'ISA + écart de température.
        Valide pour la troposphère (0–11 000 m).
        """
        alt   = max(0.0, altitude_m)                          # Altitude positive
        T_isa = T0_ISA - L_LAPSE * alt + self.delta_T        # Température ISA + déviation
        T_isa = max(T_isa, 216.65)                            # Limite stratosphère
        P     = P0_ISA * (T_isa / (T0_ISA + self.delta_T)) \
                ** (G_CONST / (L_LAPSE * R_AIR))              # Loi barométrique
        rho   = P / (R_AIR * T_isa)                          # Densité gaz parfait
        return rho, T_isa, P

    # ── Turbulence Dryden (MIL-HDBK-1797 simplifié) ──────────────────────────
    def _dryden_turbulence(self, dt: float, altitude: float,
                            airspeed: float) -> np.ndarray:
        """
        Génère des rafales de vent turbulentes par filtrage bruit blanc.
        Modèle Dryden : bruit blanc → filtre 1er ordre → spectre de turbulence.
        """
        # Intensité adaptative selon l'altitude (ciel clair vs basse altitude)
        self._turb_sigma = np.interp(altitude,
                                      [0, 30, 300],
                                      [TURBULENCE_INTENSITY_HIGH,
                                       TURBULENCE_INTENSITY_LOW,
                                       0.1])

        # Longueur d'échelle Dryden (basse altitude)
        L_w = max(10.0, min(TURBULENCE_SCALE, altitude + 10.0))  # [m]

        # Constante de temps du filtre de turbulence
        tau = L_w / airspeed                         # τ = L/V [s]

        # Bruit blanc gaussien comme excitation
        noise = np.random.randn(3) * self._turb_sigma * np.sqrt(dt)  # σ√dt

        # Filtre du 1er ordre (Euler) : dx = -x/τ·dt + noise
        self._turb_state += (-self._turb_state / tau * dt) + noise

        return self._turb_state.copy()               # Vecteur turbulence [u, v, w]

    # ── Effet de sol (IGE) ────────────────────────────────────────────────────
    def _ground_effect(self, altitude_m: float) -> float:
        """
        Facteur d'augmentation de poussée par effet de sol.
        Au sol (z=0) : gain ~6 %; à z=2R (~16 m) : effet négligeable.

        Formule empirique Cheeseman & Bennett (1955) :
        k_IGE = T_IGE / T_OGE = 1 / (1 - (R / (4z))²)
        """
        z = max(altitude_m, 0.1)                              # Évite division par zéro
        if z > 2.5 * ROTOR_RADIUS_GE:                        # OGE au-delà de 2.5R
            return 1.0                                         # Pas d'effet de sol

        ratio = ROTOR_RADIUS_GE / (4.0 * z)                  # R/(4z)
        if ratio >= 1.0:                                       # Très proche du sol
            return 1.06                                        # Gain max sécurisé
        k_ige = 1.0 / (1.0 - ratio**2)                       # Formule Cheeseman
        return float(np.clip(k_ige, 1.0, 1.06))               # Plage [1.0 → 1.06]


# ── Instance globale partageable ──────────────────────────────────────────────
default_environment = Environment(wind_speed_ms=2.0, wind_direction_deg=45.0)
