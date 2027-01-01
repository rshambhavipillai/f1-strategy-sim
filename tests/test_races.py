"""Checks the real race files."""

import pytest

from race_engine import COMPOUNDS, compare, find_plans
from races import accuracy, cars_at, load_race, race_names, real_plan
from tracks import TRACKS


@pytest.mark.parametrize("slug", list(race_names().values()))
def test_race_file_is_usable(slug):
    race = load_race(slug)
    assert race["track"] in TRACKS
    for lap in race["states"]:
        cars = cars_at(race, int(lap))
        gaps = [c.gap_s for c in cars]
        assert gaps[0] == 0 and gaps == sorted(gaps)
        assert all(c.compound in COMPOUNDS and c.tyre_age >= 0 and abs(c.pace_s) < 5 for c in cars)
        assert len({c.name for c in cars}) == len(cars)
    assert set(race["stops"]) == set(race["drivers"])


def test_real_race_can_be_simulated():
    race = load_race(race_names()["Abu Dhabi 2026"])
    cars, track = cars_at(race, 10), TRACKS[race["track"]]
    plans = [p for p, _ in find_plans(cars[0], track, 11, race["laps"])]
    results = compare(cars, 0, plans, track, 11, race["laps"], n_sim=50)
    assert results[0]["avg_position"] < 6
    assert all(lap > 10 for lap, _ in real_plan(race, cars[0].name, 10).stops)


def test_accuracy_beats_the_simple_guess():
    assert all(r["simulator"] < r["hold"] for r in accuracy()["rows"])
