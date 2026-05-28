"""
rotor_model.py — Modèle aérodynamique du rotor principal NH90
NH90 : 4 pales composites, rayon R=8.0 m, MTOW ~11 000 kg
Loi de portance basée sur la théorie du momentum et du disque actuateur.
Les variables exportées (thrust, rpm) sont importées par helicopter_dynamics.py, flight_computer.py et cockpit_display.py.
"""

import numpy as np  # Bibliothèque de calcul numérique

# ── Constantes physiques ──────────────────────────────────────────────────────
RHO_SEA_LEVEL = 1.225    # Densité de l'air au niveau de la mer [kg/m³]
G = 9.81                  # Accélération gravitationnelle [m/s²]

# ── Paramètres géométriques NH90 (données publiques) ─────────────────────────
N_BLADES       = 4        # Nombre de pales (NH90 : 4 pales composites)
ROTOR_RADIUS   = 8.0      # Rayon du rotor principal [m]
BLADE_CHORD    = 0.60     # Corde moyenne de pale [m]
BLADE_TWIST    = -10.0    # Vrillage linéaire total [°] (négatif = nose-down au tip)
AIRFOIL_CL_ALPHA = 5.73  # Pente de portance de profil [1/rad] ≈ 2π

# ── Paramètres opérationnels NH90 ─────────────────────────────────────────────
RPM_NOMINAL    = 265.0    # Régime nominal rotor [tr/min] — valeur NH90 typique
RPM_MIN        = 220.0    # Régime minimal autorisé [tr/min]
RPM_MAX        = 290.0    # Régime maximal autorisé [tr/min]
COLLECTIVE_MIN = 0.0      # Pas collectif minimum [°]
COLLECTIVE_MAX = 20.0     # Pas collectif maximum [°]
COLLECTIVE_HOVER = 8.5    # Pas collectif estimé pour hover à MTOW [°]

# ── Surfaces et solidité du rotor ─────────────────────────────────────────────
DISK_AREA   = np.pi * ROTOR_RADIUS**2              # Aire du disque rotor [m²] ≈ 201 m²
BLADE_AREA  = N_BLADES * BLADE_CHORD * ROTOR_RADIUS  # Surface totale pales [m²]
SOLIDITY    = BLADE_AREA / DISK_AREA               # Solidité σ (sans dimension) ≈ 0.095

class RotorModel:
    """
    Modèle physique du rotor NH90.
    Calcule la poussée (thrust), le couple (torque) et la vitesse induite
    par la méthode du disque actuateur + BEMT simplifié.
    """

    def __init__(self):
        self.rpm        = RPM_NOMINAL       # Vitesse rotor courante [tr/min]
        self.collective = COLLECTIVE_HOVER  # Pas collectif courant [°]
        self.thrust     = 0.0              # Poussée générée [N]
        self.torque     = 0.0              # Couple résistant [N·m]
        self.power      = 0.0              # Puissance absorbée [W]
        self.omega      = 0.0              # Vitesse angulaire [rad/s]
        self.inflow_ratio = 0.0            # Ratio d'afflux λ (sans dimension)
        self.tip_speed  = 0.0              # Vitesse de bout de pale [m/s]

    # ── Méthode principale de mise à jour ─────────────────────────────────────
    def update(self, dt: float, collective_cmd: float, rpm_cmd: float,
               altitude: float, vertical_speed: float) -> dict:
        """
        Met à jour le modèle rotor à chaque pas de temps.
        
        Paramètres
        ----------
        dt              : pas de temps [s]
        collective_cmd  : commande de pas collectif [°]
        rpm_cmd         : régime moteur commandé [tr/min]
        altitude        : altitude MSL [m]  — pour densité de l'air
        vertical_speed  : vitesse verticale hélicoptère [m/s]

        Retour
        ------
        dict avec thrust, rpm, power, torque, tip_speed, inflow_ratio
        """

        # 1. Saturation des commandes dans les limites mécaniques
        self.collective = float(np.clip(collective_cmd, COLLECTIVE_MIN, COLLECTIVE_MAX))
        rpm_target      = float(np.clip(rpm_cmd, RPM_MIN, RPM_MAX))

        # 2. Dynamique de régime moteur (inertie turbine + BTP) — lag du 1er ordre
        tau_rpm = 3.0   # Constante de temps moteur/rotor [s]
        self.rpm += (rpm_target - self.rpm) * (dt / tau_rpm)  # Filtre passe-bas

        # 3. Vitesse angulaire Ω [rad/s]
        self.omega    = self.rpm * (2.0 * np.pi / 60.0)  # Conversion tr/min → rad/s

        # 4. Vitesse de bout de pale [m/s]  V_tip = Ω × R
        self.tip_speed = self.omega * ROTOR_RADIUS

        # 5. Densité de l'air à l'altitude courante (atmosphère standard ISA)
        rho = _isa_density(altitude)  # [kg/m³]

        # 6. Angle de calage moyen pondéré (75 % de rayon — station de référence)
        theta_75 = np.radians(self.collective + 0.75 * np.degrees(BLADE_TWIST * np.pi / 180))
        # Vrillage intégré sur la plage 0→R (approximation linéaire)
        theta_mean = np.radians(self.collective) + np.radians(BLADE_TWIST * 3 / 4)

        # 7. Calcul du ratio d'afflux λ (vitesse induite normalisée)
        #    λ = v_i / (Ω·R),  équation du disque actuateur  CT = 2λ²
        #    On résout CT = (σ·Cl_α/2)·(θ_mean/3 - λ/2)  et  CT = 2λ²
        #    via Newton–Raphson (2 itérations suffisent)
        lam = 0.05   # Valeur initiale
        for _ in range(20):  # Itérations de Newton–Raphson
            CT_blade = (SOLIDITY * AIRFOIL_CL_ALPHA / 2.0) * \
                       (theta_mean / 3.0 - lam / 2.0)          # CT théorie pale
            CT_disk  = 2.0 * lam**2                             # CT disque actuateur
            f        = CT_blade - CT_disk                       # Résidu
            df       = -(SOLIDITY * AIRFOIL_CL_ALPHA) / 4.0 - 4.0 * lam  # Jacobien
            if abs(df) < 1e-12:                                 # Évite division par zéro
                break
            lam -= f / df                                       # Mise à jour Newton
            lam  = max(lam, 0.001)                              # λ toujours positif

        self.inflow_ratio = lam                                 # Sauvegarde λ

        # 8. Coefficient de poussée CT et poussée absolue [N]
        CT             = 2.0 * lam**2                          # CT sans dimension
        self.thrust    = CT * rho * DISK_AREA * self.tip_speed**2  # T = CT·ρ·A·(ΩR)²

        # 9. Coefficient de couple CQ et couple [N·m]
        #    CQ ≈ σ·Cd0/8 + CT·λ  (traînée de profil + traînée induite)
        Cd0  = 0.011          # Coefficient de traînée de profil NACA 23012
        CQ   = (SOLIDITY * Cd0 / 8.0) + CT * lam              # Coefficient de couple
        self.torque = CQ * rho * DISK_AREA * self.tip_speed**2 * ROTOR_RADIUS

        # 10. Puissance absorbée [W]
        self.power = self.torque * self.omega                  # P = Q·Ω

        # 11. Correction par la vitesse verticale (climb / descent power)
        #     En montée la puissance augmente, en descente (autorotation) elle diminue
        vi        = lam * self.tip_speed                       # Vitesse induite [m/s]
        if vi > 0.1:                                           # Évite division par zéro
            vc_norm = vertical_speed / vi                      # Vitesse climb normalisée
            self.thrust *= (1.0 + 0.5 * vc_norm)              # Correction momentum

        return {
            "thrust":       self.thrust,       # Poussée [N]
            "rpm":          self.rpm,           # Régime rotor [tr/min]
            "power":        self.power,         # Puissance [W]
            "torque":       self.torque,        # Couple [N·m]
            "tip_speed":    self.tip_speed,     # Vitesse bout de pale [m/s]
            "inflow_ratio": self.inflow_ratio,  # Ratio d'afflux λ
            "collective":   self.collective,    # Pas collectif effectif [°]
        }

    # ── Propriétés exportées vers les autres modules ──────────────────────────
    @property
    def thrust_N(self) -> float:
        """Poussée courante [N] — utilisée par helicopter_dynamics.py"""
        return float(self.thrust)

    @property
    def rpm_current(self) -> float:
        """Régime courant [tr/min] — affiché dans cockpit_display.py"""
        return float(self.rpm)


# ── Fonction utilitaire — atmosphère standard ISA ────────────────────────────
def _isa_density(altitude_m: float) -> float:
    """
    Retourne la densité de l'air selon l'atmosphère standard ISA.
    Valide de 0 à 11 000 m (troposphère).

    Paramètre : altitude_m [m]
    Retour    : rho [kg/m³]
    """
    T0   = 288.15    # Température au sol [K]
    P0   = 101325.0  # Pression au sol [Pa]
    L    = 0.0065    # Gradient thermique [K/m]
    R    = 287.05    # Constante de gaz parfait [J/(kg·K)]
    alt  = max(0.0, altitude_m)              # Pas de densité négative
    T    = T0 - L * alt                      # Température à l'altitude
    P    = P0 * (T / T0) ** (G / (L * R))   # Pression via loi barométrique
    rho  = P / (R * T)                       # Densité via gaz parfait
    return rho
