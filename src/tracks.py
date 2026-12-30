"""
Circuit data for the race engine. Written by calibration/export.py.

Fitted to every dry race of 2025 and 2026, from OpenF1 (https://openf1.org),
CC BY-NC-SA 4.0. Non-commercial use only.

pit_loss_s        median time lost by a green-flag stop. Australia had
                  too few clean ones, so its is a formula1.com figure compiled in
                  https://github.com/diogovasconcelos99/parc-ferme/pull/102
lap_s             median green-flag race lap
pace_s, wear_s    soft, medium, hard: seconds against a fresh soft, and seconds
                  lost per lap of tyre age
overtake_delta_s  pace advantage, in seconds per lap, needed to pass easily.
                  Scaled from how often cars within a second got past.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Track:
    name: str
    laps: int
    pit_loss_s: float
    lap_s: float
    pace_s: Tuple[float, float, float]
    wear_s: Tuple[float, float, float]
    overtake_delta_s: float


_TRACKS = [
    Track("Abu Dhabi", 58, 22.8, 90.4, (0.00, 0.29, 0.23), (0.062, 0.057, 0.050), 2.0),
    Track("Australia", 58, 19.3, 85.0, (0.00, -0.09, 0.08), (0.052, 0.049, 0.043), 2.1),
    Track("Austria", 71, 21.4, 73.0, (0.00, 0.09, 0.09), (0.058, 0.052, 0.044), 2.3),
    Track("Azerbaijan", 51, 21.6, 108.7, (0.00, 0.18, 0.16), (0.036, 0.041, 0.041), 3.0),
    Track("Bahrain", 57, 23.1, 98.5, (0.00, -0.01, 0.30), (0.074, 0.066, 0.057), 2.2),
    Track("Belgium", 44, 24.5, 111.9, (0.00, 0.04, 0.14), (0.057, 0.056, 0.052), 2.5),
    Track("Brazil", 71, 22.3, 79.1, (0.00, -0.10, 0.09), (0.056, 0.051, 0.044), 1.9),
    Track("Canada", 70, 20.2, 77.2, (0.00, 0.04, 0.10), (0.016, 0.022, 0.024), 2.6),
    Track("China", 56, 22.9, 98.2, (0.00, 0.27, 0.01), (0.038, 0.041, 0.039), 2.1),
    Track("Emilia Romagna", 63, 28.3, 81.6, (0.00, 0.15, 0.09), (0.049, 0.046, 0.041), 2.4),
    Track("Great Britain", 52, 21.2, 95.6, (0.00, 0.03, 0.30), (0.057, 0.054, 0.048), 2.2),
    Track("Hungary", 70, 21.9, 86.4, (0.00, 0.26, 0.22), (0.058, 0.053, 0.047), 2.6),
    Track("Italy (Monza)", 53, 25.5, 86.7, (0.00, -0.03, -0.03), (0.033, 0.036, 0.035), 2.2),
    Track("Japan", 53, 23.2, 95.5, (0.00, 0.25, 0.06), (0.045, 0.045, 0.042), 3.2),
    Track("Las Vegas", 50, 22.3, 98.5, (0.00, 0.25, 0.14), (0.041, 0.043, 0.041), 1.9),
    Track("Malaysia", 55, 27.0, 103.6, (0.00, 0.30, 0.02), (0.045, 0.046, 0.044), 1.7),
    Track("Mexico", 71, 23.0, 82.0, (0.00, 0.27, 0.30), (0.046, 0.044, 0.040), 2.5),
    Track("Miami", 57, 19.6, 94.4, (0.00, -0.03, 0.35), (0.052, 0.050, 0.045), 2.2),
    Track("Monaco", 78, 21.4, 78.9, (0.00, 0.12, 0.13), (0.043, 0.042, 0.038), 9.1),
    Track("Netherlands", 72, 19.2, 78.2, (0.00, 0.12, 0.10), (0.051, 0.047, 0.042), 3.5),
    Track("Qatar", 57, 27.3, 89.2, (0.00, 0.28, -0.02), (0.046, 0.046, 0.042), 4.3),
    Track("Saudi Arabia", 50, 20.8, 94.5, (0.00, 0.10, 0.18), (0.043, 0.044, 0.041), 2.2),
    Track("Singapore", 62, 23.8, 99.0, (0.00, 0.31, 0.35), (0.058, 0.055, 0.049), 3.2),
    Track("Spain (Barcelona)", 66, 23.1, 84.0, (0.00, 0.14, 0.09), (0.068, 0.060, 0.051), 2.0),
    Track("Spain (Madrid)", 57, 26.4, 99.8, (0.00, 0.24, -0.49), (0.019, 0.028, 0.030), 3.2),
    Track("United States", 56, 21.3, 101.8, (0.00, 0.01, 0.13), (0.058, 0.056, 0.050), 1.9),
]

TRACKS = {t.name: t for t in _TRACKS}
