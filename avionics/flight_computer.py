"""
avionics/flight_computer.py — Calculateur de vol (Flight Management Computer) NH90
Orchestre tous les modules : dynamique, contrôleurs, capteurs, filtre, bus CAN.
C'est le cerveau central de la simulation — équivalent au FMS/AFCS NH90.
IMPORTE : tous les modules du projet
EXPORTE : state_dict complet vers cockpit_display.py et main.py
"""

import numpy as np   # Calcul numérique

# ── Import de tous les modules du projet ─────────────────────────────────────
from dynamics.helicopter_dynamics   import HelicopterDynamics    # Corps rigide
from controllers.altitude_controller import AltitudeController   # Contrôleur altitude
from controllers.pitch_controller    import PitchController       # Contrôleur tangage
from filters.kalman_filter           import KalmanFilterAltitude  # Filtre Kalman
from sensors.IMU                     import IMU                   # Centrale inertielle
from avionics.can_bus                import CANBus, nh90_can_bus  # Bus CAN avionique
from environment.environment         import Environment            # Atmosphère

# ── Modes de vol du FCS NH90 ─────────────────────────────────────────────────
class FlightMode:
    GROUND     = "GROUND"        # Au sol
    TAKEOFF    = "TAKEOFF"       # Phase de décollage
    CLIMB      = "CLIMB"         # Montée vers l'altitude cible
    ALT_HOLD   = "ALT_HOLD"      # Tenue d'altitude (hover stabilisé)
    DESCENT    = "DESCENT"       # Descente
    EMERGENCY  = "EMERGENCY"     # Mode urgence (rotor RPM critique)


class FlightComputer:
    """
    Calculateur de vol central NH90.
    
    Gère le cycle complet de simulation :
    1. Lecture capteurs (IMU)
    2. Filtrage Kalman (fusion capteurs)
    3. Loi de commande (altitude + pitch controller)
    4. Dynamique physique (rotor + corps rigide)
    5. Publication sur bus CAN
    6. Log des données pour visualisation
    
    Fréquence nominale : 100 Hz (dt = 0.01 s)
    """

    def __init__(self, altitude_target: float = 100.0,
                 dt: float = 0.01):
        """
        Paramètres
        ----------
        altitude_target : altitude cible [m] (default 100 m)
        dt              : pas de temps [s] (default 10 ms = 100 Hz)
        """

        # ── Pas de temps ───────────────────────────────────────────────────────
        self.dt = float(dt)                              # Pas de temps [s]

        # ── Instanciation de tous les sous-systèmes ───────────────────────────
        self.dynamics    = HelicopterDynamics()          # Physique hélicoptère
        self.alt_ctrl    = AltitudeController()          # Contrôleur altitude
        self.pitch_ctrl  = PitchController()             # Contrôleur tangage
        self.kalman      = KalmanFilterAltitude(initial_altitude=0.0)  # Filtre Kalman
        self.imu         = IMU(seed=2024)                # Centrale inertielle
        self.environment = Environment(wind_speed_ms=2.0, wind_direction_deg=45.0)
        self.can_bus     = nh90_can_bus                  # Bus CAN partagé

        # ── Consignes de vol ───────────────────────────────────────────────────
        self.altitude_target = float(altitude_target)    # Altitude cible [m]
        self.alt_ctrl.set_altitude_target(altitude_target)  # Programme le contrôleur
        self.pitch_ctrl.set_pitch_target(0.0)            # Hover plat par défaut

        # ── Mode de vol courant ────────────────────────────────────────────────
        self.flight_mode   = FlightMode.GROUND           # Départ au sol

        # ── Données de log pour visualisation (listes Python) ─────────────────
        self.log_time      = []    # Temps [s]
        self.log_altitude  = []    # Altitude [m]
        self.log_vspeed    = []    # Vitesse verticale [m/s]
        self.log_thrust    = []    # Poussée [N]
        self.log_pitch     = []    # Angle de tangage [°]
        self.log_accel_imu = []    # Accélération IMU [m/s²]
        self.log_rpm       = []    # RPM rotor [tr/min]
        self.log_collective= []    # Pas collectif [°]
        self.log_alt_est   = []    # Altitude estimée Kalman [m]

        # ── État courant exportable ────────────────────────────────────────────
        self.current_state = {}    # Dict complet — lu par cockpit_display.py

    # ── Cycle principal de simulation ─────────────────────────────────────────
    def step(self) -> dict:
        """
        Exécute UN cycle de simulation (100 Hz).
        Retourne le dictionnaire d'état complet.
        """

        # ── 1. Environnement : vent, densité air ─────────────────────────────
        env_data = self.environment.update(
            dt        = self.dt,
            altitude  = self.dynamics.altitude,
            airspeed  = abs(self.dynamics.v_vertical)   # TAS approximé
        )

        # ── 2. Lecture IMU (capteur) ──────────────────────────────────────────
        imu_data = self.imu.update(
            dt              = self.dt,
            true_accel_z    = self.dynamics.a_vertical,    # Vraie accélération
            true_pitch_rate = self.dynamics.pitch_rate     # Vrai taux de tangage
        )

        # ── 3. Filtre de Kalman : fusion baro + IMU ────────────────────────────
        #    Baro simulé = altitude vraie + bruit (altimètre barométrique)
        baro_noise    = np.random.normal(0.0, 1.5)         # σ = 1.5 m (baro typique)
        altitude_baro = self.dynamics.altitude + baro_noise # Mesure baro bruitée
        
        kalman_out = self.kalman.step(
            dt            = self.dt,
            altitude_baro = altitude_baro,                  # Mesure altimètre
            accel_z       = imu_data["accel_z"]             # Accélération IMU filtrée
        )
        altitude_est = kalman_out["altitude_est"]           # Altitude estimée [m]
        vspeed_est   = kalman_out["vspeed_est"]             # Vspeed estimé [m/s]

        # ── 4. Contrôleur altitude (loi de commande) ──────────────────────────
        collective_cmd = self.alt_ctrl.update(
            dt               = self.dt,
            current_altitude = altitude_est,                # Utilise l'estimée Kalman !
            current_vspeed   = vspeed_est
        )

        # ── 5. Contrôleur de tangage (maintien assiette) ──────────────────────
        cyclic_cmd = self.pitch_ctrl.update(
            dt                = self.dt,
            current_pitch     = self.dynamics.pitch_angle,   # Angle tangage réel
            current_pitch_rate = imu_data["pitch_rate"]      # Taux tangage IMU
        )

        # ── 6. Mise à jour dynamique physique ─────────────────────────────────
        state = self.dynamics.update(
            dt             = self.dt,
            collective_cmd = collective_cmd,                 # Pas collectif [°]
            rpm_cmd        = 265.0,                          # RPM nominal NH90
            cyclic_pitch   = cyclic_cmd,                     # Cyclique tangage
            wind_vector    = env_data["wind_vector"]         # Vecteur vent
        )

        # ── 7. Mise à jour du mode de vol ─────────────────────────────────────
        self._update_flight_mode(state)

        # ── 8. Publication sur bus CAN ─────────────────────────────────────────
        self.can_bus.publish_state(
            state          = state,
            imu_data       = imu_data,
            alt_ctrl_status = self.alt_ctrl.status
        )

        # ── 9. Construction du dictionnaire d'état complet ────────────────────
        self.current_state = {
            **state,                                          # États dynamiques
            "altitude_est":     altitude_est,                # Kalman altitude [m]
            "vspeed_est":       vspeed_est,                  # Kalman vspeed [m/s]
            "accel_imu":        imu_data["accel_z"],          # IMU vertical [m/s²]
            "collective_cmd":   collective_cmd,               # Commande collectif [°]
            "cyclic_cmd":       cyclic_cmd,                   # Commande cyclique [°]
            "flight_mode":      self.flight_mode,             # Mode de vol
            "alt_target":       self.altitude_target,         # Consigne altitude [m]
            "can_stats":        self.can_bus.stats,           # Stats bus CAN
            "kalman_sigma_alt": kalman_out["sigma_alt"],      # Incertitude Kalman [m]
            "wind_vector":      env_data["wind_vector"].tolist(),  # Vent [m/s]
            "ground_effect":    env_data["ground_effect"],    # Facteur IGE
        }

        # ── 10. Enregistrement des données pour les graphiques ────────────────
        t = state["time"]                                    # Temps courant [s]
        self.log_time.append(t)                              # Log temps
        self.log_altitude.append(state["altitude"])          # Log altitude vraie
        self.log_vspeed.append(state["v_vertical"])          # Log vitesse verticale
        self.log_thrust.append(state["thrust"])              # Log poussée rotor
        self.log_pitch.append(state["pitch_angle"])          # Log angle tangage
        self.log_accel_imu.append(imu_data["accel_z"])       # Log accéléro IMU
        self.log_rpm.append(state["rotor_rpm"])              # Log RPM rotor
        self.log_collective.append(collective_cmd)           # Log collectif
        self.log_alt_est.append(altitude_est)                # Log Kalman altitude

        return self.current_state

    # ── Mise à jour du mode de vol ────────────────────────────────────────────
    def _update_flight_mode(self, state: dict) -> None:
        """Gère les transitions de mode de vol selon les conditions."""
        alt  = state["altitude"]                              # Altitude courante
        rpm  = state["rotor_rpm"]                             # RPM courant

        if rpm < 200.0:                                       # RPM critique < 200
            self.flight_mode = FlightMode.EMERGENCY           # Mode urgence
        elif alt < 0.5:
            self.flight_mode = FlightMode.GROUND              # Au sol
        elif alt < self.altitude_target * 0.95:              # Moins de 95 % de la cible
            self.flight_mode = FlightMode.CLIMB               # Phase montée
        elif abs(alt - self.altitude_target) < 2.0 and \
             abs(state["v_vertical"]) < 0.3:                  # Stabilisé ±2m et Vz<0.3m/s
            self.flight_mode = FlightMode.ALT_HOLD            # Hover stabilisé
        else:
            self.flight_mode = FlightMode.CLIMB               # Encore en transition

    # ── Simulation complète sur N secondes ───────────────────────────────────
    def run(self, duration_s: float) -> dict:
        """
        Lance la simulation pendant duration_s secondes.
        
        Paramètre : duration_s [s] — durée totale
        Retour    : dictionnaire des logs pour visualisation
        """
        n_steps = int(duration_s / self.dt)                  # Nombre de pas
        print(f"[FC] Simulation NH90 — {duration_s}s @ {1/self.dt:.0f} Hz "
              f"({n_steps} steps), ALT target = {self.altitude_target}m")

        for i in range(n_steps):                             # Boucle principale
            state = self.step()                              # Un cycle complet
            if i % 500 == 0:                                 # Log toutes les 5 s
                print(f"  t={state['time']:6.1f}s | ALT={state['altitude']:6.1f}m "
                      f"| Vz={state['v_vertical']:+5.2f}m/s "
                      f"| RPM={state['rotor_rpm']:5.1f} "
                      f"| T={state['thrust']/1000:.1f}kN "
                      f"| Mode={state['flight_mode']}")

        print(f"[FC] Simulation terminée — "
              f"ALT finale = {self.log_altitude[-1]:.1f}m")

        return {
            "time":       self.log_time,        # Vecteur temps
            "altitude":   self.log_altitude,    # Altitude réelle [m]
            "alt_est":    self.log_alt_est,      # Altitude Kalman [m]
            "vspeed":     self.log_vspeed,       # Vitesse verticale [m/s]
            "thrust":     self.log_thrust,       # Poussée [N]
            "pitch":      self.log_pitch,        # Tangage [°]
            "accel_imu":  self.log_accel_imu,    # Accéléro IMU [m/s²]
            "rpm":        self.log_rpm,           # RPM rotor [tr/min]
            "collective": self.log_collective,   # Collectif [°]
        }
