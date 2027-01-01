"""Checks the answers the page is drawn from."""

import json

import numpy as np
import pytest

from race_engine import OUT_S, Plan, compare, find_plans
from races import cars_at, load_race, race_names
from tracks import TRACKS
from view import answer, circuits

SLUGS = list(race_names().values())


def check(a):
    json.dumps(a, allow_nan=False)
    n_laps, n_cars = a["laps"] - a["lap"] + 1, len(a["cars"])
    for rep in a["replays"]:
        assert len(rep["laps"]) == n_laps
        clock = np.concatenate([[0], np.cumsum(rep["laps"])])
        for run in rep["runs"]:
            assert len(run["gaps"]) == len(run["stops"]) == len(run["out"]) == n_cars
            for gaps in run["gaps"]:
                # every car always moves forward on the screen
                assert (np.diff(clock[:len(gaps)] + gaps) > 0).all()
    for p in a["plans"]:
        assert sum(p["spread"]) == pytest.approx(1, abs=0.01)


def test_first_page():
    a = answer()
    check(a)
    assert a["plans"] and len(a["replays"]) >= 2
    assert a["replays"][0]["title"] == "Typical race"
    assert a["replays"][-1]["title"] == "What really happened"


@pytest.mark.parametrize("slug", SLUGS)
def test_real_races_at_start_and_end(slug):
    for done in (1, 999):
        a = answer({"race": slug, "done": done, "sims": 200})
        check(a)
        real = a["replays"][-1]
        assert real["title"] == "What really happened"
        assert a["ask"]["done"] in a["doneRange"]


def test_replay_ends_where_the_engine_says():
    a = answer({"race": SLUGS[3], "done": 20})
    for rep in a["replays"][:-1]:
        for run in rep["runs"]:
            home = [c for c, out in enumerate(run["out"]) if not out]
            assert sorted(home, key=lambda c: run["gaps"][c][-1]) == sorted(home, key=lambda c: run["finish"][c])


def test_typical_race_is_typical():
    a = answer()
    best = a["plans"][0]
    assert best["low"] <= a["replays"][0]["runs"][0]["finish"][a["you"]] <= best["high"]


def test_recording_repeats_the_same_races():
    race = load_race(SLUGS[-1])
    track, cars = TRACKS[race["track"]], cars_at(race, 15)
    plans = [p for p, _ in find_plans(cars[4], track, 16, race["laps"])]
    plain = compare(cars, 4, plans, track, 16, race["laps"], 200)
    for r in plain:
        tape = r["replay"]([150, 3, 77])
        assert (tape["position"][:, 4] == r["positions"][[150, 3, 77]]).all()
        assert (tape["time"][:, 4] == r["times"][[150, 3, 77]]).all()
        ran = tape["time"] < OUT_S
        assert np.allclose(tape["times"][-1][ran], tape["time"][ran], atol=0.01)


def test_own_race_at_its_limits():
    for ask in ({"position": 1}, {"position": 22}, {"lap": 56}, {"lap": 30, "two": True}, {"track": "Monaco", "sc": 0}):
        check(answer({"mode": "own", "sims": 200, **ask}))


def test_own_plan_is_compared_and_illegal_one_explained():
    own = {"mode": "own", "sims": 200}
    a = answer({**own, "plan": [[20, "hard"], [40, "soft"]]})
    assert [p["stops"] for p in a["plans"] if p["yours"]] == [[[20, "hard"], [40, "soft"]]]
    a = answer({**own, "plan": [[20, "medium"]]})
    assert "two different tyre compounds" in a["problem"]
    assert not any(p["yours"] for p in a["plans"])


def test_edited_rivals():
    a = answer({"mode": "own", "gap": 3, "sims": 200, "rivals": [{"name": "YOU", "gap": 1}, {"name": "X", "gap": 9, "pace": "junk"}]})
    check(a)
    assert [c["name"] for c in a["cars"]] == ["YOU*", "YOU", "X"] and a["you"] == 1


@pytest.mark.parametrize("ask", [
    [], "x", {"race": "../../etc"}, {"race": ["a"]}, {"done": "nan"}, {"driver": 7}, {"sims": 10 ** 9}, {"sims": [1]},
    {"plan": "no"}, {"plan": [[1]]}, {"plan": [[5, {}]]}, {"plan": [[float("inf"), "hard"]]}, {"plan": [[20, "<b>"]]}, {"mode": "own", "track": None, "lap": 1e99, "gap": "inf"},
    {"mode": "own", "rivals": [1, None]},
])
def test_bad_questions_still_get_an_answer(ask):
    check(answer(ask))


def test_every_track_has_an_outline():
    assert set(circuits()) >= set(TRACKS)
    for name, points in circuits().items():
        p = np.array(points)
        step = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
        assert step[-1] <= 1.5 * step[:-1].max() and len(p) == 240, name
