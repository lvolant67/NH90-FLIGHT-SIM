"""
visualization/cockpit_display.py — Affichage cockpit temps-réel (console + matplotlib)
Affiche les instruments PFD (Primary Flight Display) du NH90 en mode texte.
LIT : current_state depuis flight_computer.py (via can_bus ou direct)
IMPORTE : données rotor_rpm depuis avionics/can_bus.py (LIEN via bus CAN)
"""

import sys     # Pour stdout flush (affichage temps réel)
import os      # Pour le contrôle terminal

# ── Couleurs ANSI pour affichage terminal ─────────────────────────────────────
class Color:
    RED    = "\033[91m"    # Rouge — alarme
    YELLOW = "\033[93m"    # Jaune — attention
    GREEN  = "\033[92m"    # Vert  — normal
    CYAN   = "\033[96m"    # Cyan  — information
    BLUE   = "\033[94m"    # Bleu  — données
    RESET  = "\033[0m"     # Réinitialisation

# ── Limites d'alarme NH90 (seuils opérationnels) ─────────────────────────────
RPM_LOW_ALARM   = 230.0   # RPM bas — alarme rouge [tr/min]
RPM_HIGH_ALARM  = 285.0   # RPM haut — alarme rouge [tr/min]
ALT_TARGET_BAND = 5.0     # Bande de tolérance altitude [m] (affichage vert)
VSPEED_STABLE   = 0.5     # Seuil vitesse verticale stable [m/s]


class CockpitDisplay:
    """
    Affichage cockpit simplifié NH90 (PFD + VEMD — Vehicle and Engine Multifunction Display).
    Affiche en temps réel les paramètres de vol dans le terminal.
    En simulation longue, utilise matplotlib pour les graphiques temps-réel.
    """

    def __init__(self, update_interval: int = 100):
        """
        Paramètre : update_interval — afficher 1 frame tous les N cycles [steps]
        """
        self.update_interval = update_interval   # Fréquence d'affichage réduite
        self._frame_count    = 0                  # Compteur de cycles
        self._last_mode      = ""                 # Mémorise le dernier mode (log transitions)

    def update(self, state: dict) -> None:
        """
        Met à jour l'affichage cockpit avec le dernier état reçu.
        Appelé à chaque cycle par flight_computer.py mais n'affiche qu'à intervalle régulier.

        Paramètre : state — dictionnaire d'état complet (depuis flight_computer.py)
        """
        self._frame_count += 1                    # Incrémente le compteur

        if self._frame_count % self.update_interval != 0:  # N'affiche pas à chaque cycle
            return                                          # Skip (trop rapide pour terminal)

        # ── Récupération des valeurs clés depuis le state dict ────────────────
        t           = state.get("time",          0.0)
        altitude    = state.get("altitude",      0.0)    # [m]
        alt_est     = state.get("altitude_est",  altitude)  # Kalman [m]
        alt_target  = state.get("alt_target",    100.0)  # [m]
        vspeed      = state.get("v_vertical",    0.0)    # [m/s]
        thrust_kN   = state.get("thrust",        0.0) / 1000.0  # [kN]
        pitch       = state.get("pitch_angle",   0.0)    # [°]
        rpm         = state.get("rotor_rpm",     265.0)  # [tr/min] — LIEN rotor_model
        power_kW    = state.get("rotor_power_kW",0.0)    # [kW]
        collective  = state.get("collective",    8.5)    # [°]
        accel_imu   = state.get("accel_imu",     0.0)    # [m/s²] — LIEN IMU
        flight_mode = state.get("flight_mode",   "---")  # Mode FCS
        mass        = state.get("mass",          7900.0) # [kg]

        # ── Couleur RPM ────────────────────────────────────────────────────────
        if rpm < RPM_LOW_ALARM or rpm > RPM_HIGH_ALARM:
            rpm_color = Color.RED       # Alarme
        elif rpm < 240 or rpm > 275:
            rpm_color = Color.YELLOW    # Attention
        else:
            rpm_color = Color.GREEN     # Normal

        # ── Couleur altitude ──────────────────────────────────────────────────
        if abs(altitude - alt_target) < ALT_TARGET_BAND and abs(vspeed) < VSPEED_STABLE:
            alt_color = Color.GREEN     # Stabilisé sur la cible
        elif altitude > alt_target + 5.0:
            alt_color = Color.YELLOW    # Au-dessus de la cible
        else:
            alt_color = Color.CYAN      # En montée

        # ── Couleur vitesse verticale ─────────────────────────────────────────
        if abs(vspeed) < VSPEED_STABLE:
            vs_color = Color.GREEN      # Hover stable
        elif vspeed > 5.0 or vspeed < -3.0:
            vs_color = Color.RED        # Taux excessif
        else:
            vs_color = Color.YELLOW     # Transition normale

        # ── Indicateur de mode ────────────────────────────────────────────────
        mode_str = f"[ {flight_mode:10s} ]"               # Mode de vol formaté

        # ── Affichage PFD (Primary Flight Display) ────────────────────────────
        print(f"\r{Color.BLUE}NH90 PFD{Color.RESET} | "
              f"t={t:6.1f}s | "
              f"{alt_color}ALT={altitude:6.1f}m{Color.RESET}(K:{alt_est:6.1f}) | "
              f"{vs_color}Vz={vspeed:+5.2f}m/s{Color.RESET} | "
              f"T={thrust_kN:.1f}kN | "
              f"P={pitch:+5.1f}° | "
              f"{rpm_color}RPM={rpm:5.1f}{Color.RESET} | "
              f"COL={collective:4.1f}° | "
              f"IMU={accel_imu:+5.2f}m/s² | "
              f"{Color.CYAN}{mode_str}{Color.RESET}",
              end="", flush=True)                          # Écrit sur la même ligne

        # ── Log des transitions de mode ───────────────────────────────────────
        if flight_mode != self._last_mode:                  # Changement de mode
            print(f"\n[{t:6.1f}s] ✈  Mode: {self._last_mode} → {flight_mode}")
            self._last_mode = flight_mode                   # Mémorise le nouveau mode

    def print_final_report(self, logs: dict) -> None:
        """
        Affiche le rapport final de simulation.
        Appelé par main.py après la fin de la simulation.

        Paramètre : logs — dict avec listes de données historiques
        """
        import numpy as np   # Import local pour éviter dépendance circulaire

        time_arr = np.array(logs["time"])          # Vecteur temps
        alt_arr  = np.array(logs["altitude"])      # Altitude [m]
        vsp_arr  = np.array(logs["vspeed"])        # Vitesse verticale [m/s]
        thr_arr  = np.array(logs["thrust"])        # Poussée [N]
        rpm_arr  = np.array(logs["rpm"])           # RPM [tr/min]

        print(f"\n{'═'*60}")
        print(f"  RAPPORT FINAL SIMULATION NH90")
        print(f"{'═'*60}")
        print(f"  Durée totale         : {time_arr[-1]:.1f} s")
        print(f"  Altitude finale      : {alt_arr[-1]:.1f} m")
        print(f"  Altitude max atteinte: {alt_arr.max():.1f} m")
        print(f"  Vz finale            : {vsp_arr[-1]:+.3f} m/s")
        print(f"  Poussée finale       : {thr_arr[-1]/1000:.2f} kN")
        print(f"  RPM final            : {rpm_arr[-1]:.1f} tr/min")

        # Détection de la stabilisation
        stable_mask = (np.abs(alt_arr - 100.0) < 2.0) & (np.abs(vsp_arr) < 0.3)
        if stable_mask.any():                                      # Si jamais stable
            t_stable = time_arr[stable_mask][0]                    # Première stabilisation
            print(f"  {Color.GREEN}✓ Hover 100m stabilisé à t={t_stable:.1f}s{Color.RESET}")
        else:
            print(f"  {Color.YELLOW}⚠ Stabilisation non atteinte{Color.RESET}")

        print(f"{'═'*60}")
