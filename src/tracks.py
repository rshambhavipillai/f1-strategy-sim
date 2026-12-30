"""
Circuit data for the race engine.

laps, pit_loss_s
    2026 figures (race distance and green-flag pit stop time loss), as compiled
    from formula1.com in
    https://github.com/diogovasconcelos99/parc-ferme/pull/102
    Bahrain and Saudi Arabia were not in that list. Their pit loss is from
    https://grandprixsim.com/f1-pit-strategy-simulator/ and Madrid's is an
    estimate.
wear
    ASSUMPTION. Multiplier on tyre degradation, set from the hardest compound
    nominated for the race (C3 = 1.0, C2 = 1.15, C1 = 1.3).
overtake_delta_s
    ASSUMPTION. Pace advantage, in seconds per lap, needed to pass easily.

The assumptions have not been fitted to race data yet.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Track:
    name: str
    laps: int
    pit_loss_s: float
    wear: float = 1.0
    overtake_delta_s: float = 0.8


_TRACKS = [
    Track("Abu Dhabi", 58, 21.8, 1.0, 0.8),
    Track("Australia", 58, 19.3, 1.0, 1.0),
    Track("Austria", 71, 20.0, 1.0, 0.6),
    Track("Azerbaijan", 51, 19.3, 1.0, 0.5),
    Track("Bahrain", 57, 22.5, 1.3, 0.5),
    Track("Belgium", 44, 18.5, 1.15, 0.5),
    Track("Brazil", 71, 21.8, 1.0, 0.6),
    Track("Canada", 70, 18.3, 1.0, 0.7),
    Track("China", 56, 23.7, 1.15, 0.6),
    Track("Great Britain", 52, 20.0, 1.3, 0.7),
    Track("Hungary", 70, 20.6, 1.0, 1.3),
    Track("Italy (Monza)", 53, 24.1, 1.0, 0.6),
    Track("Japan", 53, 23.8, 1.3, 1.1),
    Track("Las Vegas", 50, 20.0, 1.0, 0.5),
    Track("Mexico", 71, 21.8, 1.0, 0.8),
    Track("Miami", 57, 18.8, 1.0, 0.8),
    Track("Monaco", 78, 19.9, 1.0, 3.0),
    Track("Netherlands", 72, 18.1, 1.15, 1.2),
    Track("Qatar", 57, 26.2, 1.3, 0.9),
    Track("Saudi Arabia", 50, 19.5, 1.0, 0.7),
    Track("Singapore", 62, 22.4, 1.0, 1.4),
    Track("Spain (Barcelona)", 66, 23.0, 1.15, 0.9),
    Track("Spain (Madrid)", 57, 21.0, 1.15, 0.9),
    Track("United States", 56, 19.9, 1.15, 0.6),
]

TRACKS = {t.name: t for t in _TRACKS}
