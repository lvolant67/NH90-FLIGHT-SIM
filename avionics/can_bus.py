"""
avionics/can_bus.py — Simulation du bus CAN avionique NH90 (ARINC 825 / MIL-STD-1553 style)
Le NH90 utilise un bus CAN avionique pour l'échange entre calculateurs.
Ce module simule : IDs de messages, arbitrage, timestamp, latence, erreurs de bus.
LIT : état hélicoptère depuis flight_computer.py (via publish)
EXPORTE : messages CAN vers tous les modules avioniques
"""

import time      # Pour le timestamp réel
import random    # Pour simuler erreurs de bus
from collections import deque    # File FIFO pour buffer de messages
from dataclasses import dataclass, field  # Structure de données propre
from typing import Any, Dict, Optional    # Typage explicite

# ── Identifiants de messages CAN (arbitrage par priorité — ID bas = haute priorité) ──
CAN_ID = {
    # Priorité 1 — Critique sécurité (< 10 ms)
    "ROTOR_RPM":        0x001,    # Vitesse rotor [tr/min]
    "ROTOR_THRUST":     0x002,    # Poussée rotor [N]
    "ALTITUDE_EST":     0x010,    # Altitude estimée Kalman [m]
    "VSPEED_EST":       0x011,    # Vitesse verticale estimée [m/s]
    "PITCH_ANGLE":      0x020,    # Angle de tangage [°]
    # Priorité 2 — Contrôle vol (< 50 ms)
    "COLLECTIVE_CMD":   0x100,    # Commande collectif [°]
    "CYCLIC_CMD":       0x101,    # Commande cyclique [°]
    "ALT_TARGET":       0x110,    # Consigne altitude [m]
    # Priorité 3 — Monitoring (< 200 ms)
    "ENGINE_POWER":     0x200,    # Puissance moteur [kW]
    "FUEL_MASS":        0x201,    # Masse carburant [kg]
    "IMU_ACCEL":        0x300,    # Accélération IMU [m/s²]
    "IMU_GYRO":         0x301,    # Gyroscope [°/s]
    # Priorité 4 — Maintenance (background)
    "FAULT_STATUS":     0x400,    # Codes de panne (ETXO FMS)
    "BIT_STATUS":       0x401,    # Built-In Test status
}

# ── Paramètres du bus CAN ─────────────────────────────────────────────────────
CAN_BITRATE_BPS      = 1_000_000   # 1 Mbit/s (CAN-FD capable)
CAN_BUFFER_SIZE      = 256         # Taille du buffer FIFO [messages]
CAN_BUS_ERROR_RATE   = 0.001       # Taux d'erreur bus simulé (0.1 %)
CAN_MAX_LATENCY_MS   = 2.0         # Latence maximale de transmission [ms]


@dataclass
class CANMessage:
    """
    Structure d'un message CAN avionique.
    Chaque message a un ID, des données, et un timestamp.
    """
    can_id:    int            # Identifiant CAN (11 bits, 0x000–0x7FF)
    data:      float          # Valeur transportée (float 32-bit encodé)
    label:     str            # Nom lisible du signal
    timestamp: float = field(default_factory=time.monotonic)  # Horodatage [s]
    valid:     bool  = True   # Flag validité (False si erreur bus)
    source:    str   = "FC"   # Source : FC (Flight Computer), AFCS, FADEC…


class CANBus:
    """
    Simulation d'un bus CAN avionique NH90.
    Gère la publication, l'abonnement et la récupération des messages.
    Reproduit le comportement d'un bus CAN industriel (arbitrage, latence, BER).
    """

    def __init__(self):
        # ── Buffer FIFO des messages (taille limitée = comportement temps réel) ─
        self._buffer: deque = deque(maxlen=CAN_BUFFER_SIZE)  # File circulaire

        # ── Dernier message reçu par ID (latest value table — LVT) ──────────
        self._latest: Dict[int, CANMessage] = {}             # {can_id → message}

        # ── Statistiques de bus ────────────────────────────────────────────────
        self.tx_count    = 0    # Compteur messages émis
        self.rx_count    = 0    # Compteur messages reçus
        self.error_count = 0    # Compteur erreurs de bus
        self.bus_load    = 0.0  # Charge du bus [0–1]

        # ── Abonnés (callbacks par ID) ────────────────────────────────────────
        self._subscribers: Dict[int, list] = {}              # {can_id → [callbacks]}

    # ── Publication d'un message ──────────────────────────────────────────────
    def publish(self, label: str, value: float,
                source: str = "FC") -> Optional[CANMessage]:
        """
        Publie une valeur sur le bus CAN.

        Paramètres
        ----------
        label  : nom du signal (clé dans CAN_ID)
        value  : valeur à transmettre
        source : calculateur émetteur

        Retour : CANMessage créé, ou None si erreur de bus
        """
        if label not in CAN_ID:                             # Vérifie l'ID connu
            return None                                     # ID inconnu → drop

        can_id = CAN_ID[label]                             # Récupère l'identifiant

        # Simulation d'erreur de bus (Bit Error Rate)
        if random.random() < CAN_BUS_ERROR_RATE:           # Erreur aléatoire
            self.error_count += 1                          # Compteur erreurs
            msg = CANMessage(can_id=can_id, data=value,
                              label=label, valid=False, source=source)
            return msg                                     # Message invalide

        # Ajout de latence simulée (jitter réseau)
        latency = random.uniform(0, CAN_MAX_LATENCY_MS / 1000.0)  # Latence aléatoire

        # Création du message CAN
        msg = CANMessage(
            can_id    = can_id,                           # Identifiant CAN
            data      = float(value),                     # Valeur encodée
            label     = label,                            # Étiquette lisible
            timestamp = time.monotonic() + latency,       # Horodatage + latence
            valid     = True,                             # Message valide
            source    = source                            # Source calculateur
        )

        # Dépôt dans le buffer FIFO
        self._buffer.append(msg)                          # Ajout en queue

        # Mise à jour de la table latest-value
        self._latest[can_id] = msg                        # Écrase l'ancienne valeur

        # Notification des abonnés (callback)
        if can_id in self._subscribers:
            for callback in self._subscribers[can_id]:   # Parcourt les callbacks
                callback(msg)                             # Appelle le callback

        self.tx_count += 1                               # Compteur TX
        return msg                                        # Retourne le message

    # ── Lecture du dernier message par label ──────────────────────────────────
    def read(self, label: str) -> Optional[float]:
        """
        Lit la dernière valeur reçue pour un signal donné (Latest Value Table).

        Paramètre : label — nom du signal (ex. "ROTOR_RPM")
        Retour    : valeur float ou None si pas encore reçu
        """
        if label not in CAN_ID:                          # Vérifie l'existence
            return None
        can_id = CAN_ID[label]                           # ID du signal
        msg = self._latest.get(can_id)                   # Cherche dans la LVT
        if msg is None or not msg.valid:                 # Message absent ou invalide
            return None
        return float(msg.data)                           # Retourne la valeur

    # ── Abonnement à un signal ────────────────────────────────────────────────
    def subscribe(self, label: str, callback) -> None:
        """
        S'abonne à un signal CAN pour recevoir des notifications.

        Paramètres
        ----------
        label    : nom du signal
        callback : fonction appelée à chaque nouveau message (fn(msg: CANMessage))
        """
        if label not in CAN_ID:
            return                                        # Ignore les labels inconnus
        can_id = CAN_ID[label]
        if can_id not in self._subscribers:
            self._subscribers[can_id] = []               # Crée la liste si absente
        self._subscribers[can_id].append(callback)       # Ajoute le callback

    # ── Publication de l'état complet (depuis flight_computer.py) ────────────
    def publish_state(self, state: dict, imu_data: dict,
                       alt_ctrl_status: dict) -> None:
        """
        Publie tous les signaux de l'état hélicoptère sur le bus CAN.
        Appelé à chaque cycle par flight_computer.py.

        Paramètres
        ----------
        state          : dict état hélicoptère (depuis helicopter_dynamics.py)
        imu_data       : dict mesures IMU (depuis sensors/IMU.py)
        alt_ctrl_status: dict état contrôleur altitude
        """
        # Signaux critiques — priorité haute
        self.publish("ROTOR_RPM",    state.get("rotor_rpm", 0.0))
        self.publish("ROTOR_THRUST", state.get("thrust", 0.0))
        self.publish("ALTITUDE_EST", state.get("altitude", 0.0))
        self.publish("VSPEED_EST",   state.get("v_vertical", 0.0))
        self.publish("PITCH_ANGLE",  state.get("pitch_angle", 0.0))

        # Signaux commandes — priorité moyenne
        self.publish("COLLECTIVE_CMD", alt_ctrl_status.get("collective_cmd", 0.0))
        self.publish("ALT_TARGET",     alt_ctrl_status.get("altitude_target", 0.0))

        # Signaux monitoring — priorité basse
        self.publish("ENGINE_POWER", state.get("rotor_power_kW", 0.0))
        self.publish("FUEL_MASS",    state.get("mass", 0.0))

        # Données IMU
        self.publish("IMU_ACCEL",    imu_data.get("accel_z", 0.0), source="IMU")
        self.publish("IMU_GYRO",     imu_data.get("pitch_rate", 0.0), source="IMU")

    # ── Statistiques ──────────────────────────────────────────────────────────
    @property
    def stats(self) -> dict:
        """Retourne les statistiques du bus CAN pour l'affichage cockpit."""
        total = max(self.tx_count + self.error_count, 1)   # Évite div/0
        return {
            "tx_count":    self.tx_count,                   # Messages émis
            "error_count": self.error_count,                # Erreurs détectées
            "error_rate":  self.error_count / total,        # Taux d'erreur réel
            "buffer_fill": len(self._buffer) / CAN_BUFFER_SIZE,  # Remplissage buffer
        }


# ── Instance globale partagée entre les modules avioniques ────────────────────
nh90_can_bus = CANBus()    # Bus CAN partagé — importé par flight_computer.py
