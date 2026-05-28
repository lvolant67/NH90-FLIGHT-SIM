"""
PID.py — Régulateur PID générique avec anti-windup et filtrage dérivée
Classe de base réutilisée par altitude_controller.py et pitch_controller.py.
Inspiré des implémentations temps-réel embarqués (DO-178C style).
"""

import numpy as np   # Pour le clamp et les opérations numériques

class PIDController:
    """
    Régulateur Proportionnel–Intégral–Dérivé discret avec :
    - Anti-windup par clamping (saturateur sur l'intégrale)
    - Filtrage passe-bas de la dérivée (évite le bruit)
    - Saturation de la sortie
    - Reset de l'intégrale sur demande
    """

    def __init__(self, kp: float, ki: float, kd: float,
                 output_min: float = -np.inf, output_max: float = np.inf,
                 derivative_filter_hz: float = 10.0,
                 name: str = "PID"):
        """
        Paramètres
        ----------
        kp                 : Gain proportionnel
        ki                 : Gain intégral
        kd                 : Gain dérivé
        output_min         : Saturation basse de la sortie
        output_max         : Saturation haute de la sortie
        derivative_filter_hz : Fréquence de coupure du filtre dérivée [Hz]
        name               : Identifiant pour les logs
        """
        # ── Gains ─────────────────────────────────────────────────────────────
        self.kp = float(kp)                  # Gain P
        self.ki = float(ki)                  # Gain I
        self.kd = float(kd)                  # Gain D

        # ── Limites de sortie ─────────────────────────────────────────────────
        self.out_min = float(output_min)     # Borne basse (ex. 0° pour collectif)
        self.out_max = float(output_max)     # Borne haute (ex. 20° pour collectif)

        # ── Filtre dérivée ─────────────────────────────────────────────────────
        self.filter_hz  = float(derivative_filter_hz)   # Fréquence de coupure [Hz]

        # ── État interne ───────────────────────────────────────────────────────
        self._integral      = 0.0            # Accumulateur intégrale
        self._prev_error    = 0.0            # Erreur au pas précédent
        self._prev_deriv    = 0.0            # Dérivée filtrée au pas précédent
        self._initialized   = False          # Premier appel ?

        self.name = name                     # Nom pour debug

    # ── Calcul d'un pas PID ───────────────────────────────────────────────────
    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        """
        Calcule la commande PID pour un pas de temps.

        Paramètres
        ----------
        setpoint    : consigne (valeur désirée)
        measurement : mesure courante
        dt          : pas de temps [s]

        Retour
        ------
        commande PID saturée dans [out_min, out_max]
        """

        # 1. Protection contre un pas de temps nul ou négatif
        if dt <= 1e-9:
            return np.clip(self.kp * (setpoint - measurement),
                           self.out_min, self.out_max)

        # 2. Calcul de l'erreur courante
        error = setpoint - measurement                    # e = consigne - mesure

        # 3. Terme Proportionnel
        P = self.kp * error                              # P = Kp·e

        # 4. Terme Intégral avec anti-windup par clamping
        #    On n'intègre que si la sortie n'est pas saturée (ou que l'intégrale
        #    va dans le sens de réduction de la saturation)
        self._integral += error * dt                     # Intégration rectangulaire
        # Anti-windup : limite l'accumulateur pour éviter overshoot lors de désat.
        integral_max = (self.out_max - self.out_min) / max(self.ki, 1e-9)
        self._integral = float(np.clip(self._integral, -integral_max, integral_max))
        I = self.ki * self._integral                     # I = Ki·∫e·dt

        # 5. Terme Dérivé avec filtre passe-bas (évite amplification du bruit)
        if not self._initialized:                        # Premier appel → dérivée = 0
            raw_deriv = 0.0
            self._initialized = True
        else:
            raw_deriv = (error - self._prev_error) / dt  # Dérivée discrète

        # Filtre passe-bas 1er ordre pour la dérivée : α = ωc/(ωc + 1/dt)
        wc     = 2.0 * np.pi * self.filter_hz           # Pulsation de coupure [rad/s]
        alpha  = wc * dt / (1.0 + wc * dt)              # Coefficient de filtre
        filtered_deriv = alpha * raw_deriv + \
                         (1.0 - alpha) * self._prev_deriv  # Filtre récursif
        self._prev_deriv = filtered_deriv                # Mémorisation
        D = self.kd * filtered_deriv                     # D = Kd·(de/dt)

        # 6. Sortie totale PID
        output = P + I + D                               # u = P + I + D

        # 7. Saturation de la sortie
        output_sat = float(np.clip(output, self.out_min, self.out_max))

        # 8. Anti-windup de Back-calculation : si on est saturé, on corrige l'intégrale
        if self.ki > 1e-9:
            self._integral += (output_sat - output) / self.ki  # Back-calculation

        # 9. Mémorisation erreur pour le prochain pas
        self._prev_error = error

        return output_sat                                # Retourne commande saturée

    # ── Remise à zéro ─────────────────────────────────────────────────────────
    def reset(self):
        """Réinitialise l'intégrale et les états — à appeler lors d'un changement de mode."""
        self._integral    = 0.0   # Efface l'intégrale accumulée
        self._prev_error  = 0.0   # Efface l'erreur précédente
        self._prev_deriv  = 0.0   # Efface la dérivée filtrée
        self._initialized = False # Force re-init au prochain appel

    # ── Propriétés de debug ───────────────────────────────────────────────────
    @property
    def integral_value(self) -> float:
        """Valeur courante de l'intégrale (utile pour diagnostics)."""
        return float(self._integral)

    def __repr__(self) -> str:
        return (f"PIDController('{self.name}', Kp={self.kp}, Ki={self.ki}, "
                f"Kd={self.kd}, lim=[{self.out_min},{self.out_max}])")
