"""
main.py — Point d'entrée principal de la simulation NH90-FLIGHT-SIM
Lance la simulation complète et génère les 6 graphiques demandés :
  1. Altitude [m]                   4. Angle de tangage [°]
  2. Vitesse verticale [m/s]        5. Accélération IMU verticale [m/s²]
  3. Poussée rotor [N]              6. RPM rotor [tr/min]

Objectif : atteindre 100 m stabilisés, Vz ≈ 0, sans divergence.

Usage : python main.py
"""

import sys                  # Gestion des chemins Python
import os                   # Opérations système
import numpy as np          # Calcul numérique
import matplotlib           # Backend matplotlib
matplotlib.use("Agg")       # Rendu sans écran (Agg = PNG headless)
import matplotlib.pyplot as plt           # Graphiques
import matplotlib.gridspec as gridspec    # Mise en page grille

# ── Configuration du chemin d'import ─────────────────────────────────────────
# Permet d'importer depuis les sous-dossiers du projet
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))   # Dossier racine du projet
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)                         # Ajoute au path Python

# ── Import du calculateur de vol (orchestre tout le projet) ───────────────────
from avionics.flight_computer    import FlightComputer       # Cerveau central
from visualization.cockpit_display import CockpitDisplay     # Affichage cockpit

# ── Paramètres de simulation ──────────────────────────────────────────────────
ALTITUDE_TARGET = 100.0    # Altitude cible [m] — objectif simulation
SIMULATION_TIME = 400.0    # Durée totale [s] (2 minutes pour stabilisation)
DT              = 0.01     # Pas de temps [s] = 100 Hz (standard FCS embarqué)
DISPLAY_INTERVAL = 200     # Afficher 1 ligne tous les 200 cycles (toutes les 2 s)


def run_simulation():
    """
    Fonction principale : initialise, exécute, visualise la simulation NH90.
    """

    print("=" * 65)
    print("  NH90 FLIGHT SIMULATION — Mécatronique Strasbourg 2022")
    print("  Simulation physique : dynamique rotor + Kalman + FCS + CAN")
    print("=" * 65)

    # ── 1. Instanciation du calculateur de vol ────────────────────────────────
    fc = FlightComputer(
        altitude_target = ALTITUDE_TARGET,   # Cible 100 m
        dt              = DT                 # 100 Hz
    )

    # ── 2. Affichage cockpit ────────────────────────────────────────────────────
    cockpit = CockpitDisplay(update_interval=DISPLAY_INTERVAL)

    # ── 3. Boucle de simulation ────────────────────────────────────────────────
    n_steps = int(SIMULATION_TIME / DT)     # Nombre total de pas
    print(f"\nLancement : {SIMULATION_TIME}s @ {1/DT:.0f}Hz ({n_steps} pas)")
    print(f"Cible : ALT = {ALTITUDE_TARGET}m stabilisée, Vz ≈ 0\n")

    for i in range(n_steps):               # Boucle 100 Hz principale
        state = fc.step()                  # UN cycle complet (dynamique + contrôle)
        cockpit.update(state)              # Mise à jour affichage cockpit

    # ── 4. Rapport final ────────────────────────────────────────────────────────
    logs = {
        "time":      fc.log_time,          # Vecteur temps [s]
        "altitude":  fc.log_altitude,      # Altitude réelle [m]
        "alt_est":   fc.log_alt_est,        # Altitude Kalman [m]
        "vspeed":    fc.log_vspeed,         # Vitesse verticale [m/s]
        "thrust":    fc.log_thrust,         # Poussée rotor [N]
        "pitch":     fc.log_pitch,          # Angle de tangage [°]
        "accel_imu": fc.log_accel_imu,      # Accélération IMU [m/s²]
        "rpm":       fc.log_rpm,            # RPM rotor [tr/min]
        "collective":fc.log_collective,    # Pas collectif [°]
    }

    print()  # Nouvelle ligne après le PFD temps-réel
    cockpit.print_final_report(logs)       # Rapport final console

    # ── 5. Génération des graphiques ───────────────────────────────────────────
    _plot_results(logs)

    return logs


def _plot_results(logs: dict) -> None:
    """
    Génère les 6 graphiques de résultats de simulation.
    Sauvegarde en PNG haute résolution.

    Graphiques :
      [0,0] Altitude             [0,1] Vitesse verticale
      [1,0] Poussée rotor        [1,1] Angle de tangage
      [2,0] Accélération IMU     [2,1] RPM rotor
    """

    # Conversion en tableaux numpy pour les calculs
    t       = np.array(logs["time"])           # Temps [s]
    alt     = np.array(logs["altitude"])       # Altitude vraie [m]
    alt_k   = np.array(logs["alt_est"])         # Altitude Kalman [m]
    vspd    = np.array(logs["vspeed"])          # Vitesse verticale [m/s]
    thrust  = np.array(logs["thrust"]) / 1000.0  # Poussée → kN
    pitch   = np.array(logs["pitch"])           # Tangage [°]
    accel   = np.array(logs["accel_imu"])       # Accéléro IMU [m/s²]
    rpm     = np.array(logs["rpm"])             # RPM [tr/min]

    # ── Style matplotlib ──────────────────────────────────────────────────────
    plt.style.use("dark_background")           # Fond sombre (style cockpit)
    fig = plt.figure(figsize=(16, 14), dpi=120)    # Figure 16×14 pouces
    fig.patch.set_facecolor("#0d1117")             # Fond très sombre
    gs  = gridspec.GridSpec(3, 2, figure=fig,
                             hspace=0.45, wspace=0.32)  # Grille 3×2

    # ── Couleurs cohérentes avec un cockpit militaire ─────────────────────────
    C_GREEN  = "#00ff88"    # Vert — signaux nominaux
    C_CYAN   = "#00ccff"    # Cyan — estimées Kalman
    C_YELLOW = "#ffcc00"    # Jaune — références / cibles
    C_RED    = "#ff4444"    # Rouge — alarmes
    C_GRAY   = "#888888"    # Gris  — fond / grille
    C_ORANGE = "#ff8800"    # Orange — commandes

    def style_ax(ax, title, ylabel, color=C_GREEN):
        """Applique le style cockpit à un axe matplotlib."""
        ax.set_facecolor("#111820")                    # Fond de graphe sombre
        ax.set_title(title, color="white", fontsize=10,
                     fontweight="bold", pad=6)         # Titre blanc gras
        ax.set_ylabel(ylabel, color=color, fontsize=9) # Étiquette Y colorée
        ax.set_xlabel("Temps [s]", color=C_GRAY, fontsize=8)  # Axe X gris
        ax.tick_params(colors=C_GRAY, labelsize=8)    # Graduations grises
        ax.spines["bottom"].set_color(C_GRAY)         # Bordure basse grise
        ax.spines["left"].set_color(C_GRAY)            # Bordure gauche grise
        ax.spines["top"].set_visible(False)            # Cache bordure haut
        ax.spines["right"].set_visible(False)          # Cache bordure droite
        ax.grid(True, color=C_GRAY, alpha=0.2,
                linestyle="--", linewidth=0.5)         # Grille discrète

    # ── Graphique 1 : Altitude ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, alt,   color=C_GREEN,  lw=1.5, label="Altitude réelle [m]")
    ax1.plot(t, alt_k, color=C_CYAN,   lw=1.0, alpha=0.7, linestyle="--",
             label="Kalman estimée [m]")
    ax1.axhline(100.0, color=C_YELLOW, lw=1.0, linestyle=":",
                alpha=0.8, label="Cible 100 m")          # Ligne cible 100 m
    ax1.fill_between(t, 98, 102, color=C_YELLOW, alpha=0.05,
                     label="Zone ±2m")                    # Bande de tolérance
    style_ax(ax1, "① ALTITUDE", "Altitude [m]", C_GREEN)
    ax1.legend(loc="lower right", fontsize=7, facecolor="#1a2030")

    # ── Graphique 2 : Vitesse verticale ───────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, vspd, color=C_ORANGE, lw=1.5, label="Vitesse verticale [m/s]")
    ax2.axhline(0.0, color=C_GRAY, lw=0.8, linestyle="--", alpha=0.5)  # Zéro
    ax2.axhline(+0.3, color=C_YELLOW, lw=0.5, linestyle=":", alpha=0.5,
                label="Seuil stable ±0.3m/s")           # Seuil de stabilité
    ax2.axhline(-0.3, color=C_YELLOW, lw=0.5, linestyle=":", alpha=0.5)
    style_ax(ax2, "② VITESSE VERTICALE", "Vz [m/s]", C_ORANGE)
    ax2.legend(loc="upper right", fontsize=7, facecolor="#1a2030")

    # ── Graphique 3 : Poussée rotor ───────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, thrust, color=C_RED, lw=1.5, label="Poussée rotor [kN]")
    # Ligne de poids (mg) pour référence hover
    weight_kN = 7900 * 9.81 / 1000.0                    # Poids masse nominale [kN]
    ax3.axhline(weight_kN, color=C_YELLOW, lw=0.8, linestyle="--",
                alpha=0.7, label=f"Poids {weight_kN:.1f} kN")
    style_ax(ax3, "③ POUSSÉE ROTOR", "Thrust [kN]", C_RED)
    ax3.legend(loc="upper right", fontsize=7, facecolor="#1a2030")

    # ── Graphique 4 : Angle de tangage ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t, pitch, color="#cc88ff", lw=1.5, label="Tangage [°]")
    ax4.axhline(0.0, color=C_GRAY, lw=0.8, linestyle="--", alpha=0.5)
    style_ax(ax4, "④ TANGAGE (PITCH)", "Pitch [°]", "#cc88ff")
    ax4.legend(loc="upper right", fontsize=7, facecolor="#1a2030")

    # ── Graphique 5 : Accélération IMU verticale ──────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(t, accel, color=C_CYAN, lw=0.9, alpha=0.8,
             label="IMU accel verticale [m/s²]")
    ax5.axhline(0.0, color=C_GRAY, lw=0.8, linestyle="--", alpha=0.5)
    style_ax(ax5, "⑤ ACCÉLÉRATION IMU VERTICALE", "az [m/s²]", C_CYAN)
    ax5.legend(loc="upper right", fontsize=7, facecolor="#1a2030")

    # ── Graphique 6 : RPM rotor ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(t, rpm, color=C_YELLOW, lw=1.5, label="RPM rotor [tr/min]")
    ax6.axhline(265.0, color=C_GREEN, lw=0.8, linestyle="--",
                alpha=0.7, label="RPM nominal 265")      # Ligne régime nominal
    ax6.axhline(230.0, color=C_RED, lw=0.5, linestyle=":",
                alpha=0.5, label="Alarme basse 230")     # Alarme basse
    ax6.axhline(285.0, color=C_RED, lw=0.5, linestyle=":",
                alpha=0.5, label="Alarme haute 285")     # Alarme haute
    style_ax(ax6, "⑥ RPM ROTOR", "RPM [tr/min]", C_YELLOW)
    ax6.legend(loc="lower right", fontsize=7, facecolor="#1a2030")

    # ── Titre global ──────────────────────────────────────────────────────────
    fig.suptitle(
        "NH90-FLIGHT-SIM — Simulation Physique Hélicoptère\n"
        "Rotor BEMT · Kalman Filter · Cascade PID · CAN Bus · IMU\n"
        "L. VOLANT — Ingénieur Mécatronique — Airbus Helicopters NH90/H145",
        color="white", fontsize=11, fontweight="bold",
        y=0.98                                           # Position titre
    )

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    output_path = os.path.join(PROJECT_ROOT, "simulation_results.png")  # Chemin de sortie
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())          # PNG haute résolution
    plt.close(fig)                                      # Libère la mémoire
    print(f"\n[PLOT] Graphiques sauvegardés : {output_path}")


# ── Point d'entrée ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logs = run_simulation()   # Lance la simulation complète
