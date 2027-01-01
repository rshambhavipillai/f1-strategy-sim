"""Checks that the race engine behaves like a race."""

import numpy as np
import pytest

from race_engine import (
    Car, Plan, compare, default_grid, find_plans, simulate, too_close, validate_plan,
)
from tracks import TRACKS

MIAMI = TRACKS["Miami"]


def finish(plans, track=MIAMI, position=5, gap=1.6, lap=1, compound="medium", age=0, pace=0.0, **kw):
    car = Car("You", gap, compound, age, pace)
    grid = default_grid(car, position, lap)
    results = compare(grid, position - 1, plans, track, lap, track.laps, n_sim=200, **kw)
    return {r["plan"].label: r for r in results}


def test_stopping_every_lap_is_worst():
    sensible = Plan([(25, "hard")])
    silly = Plan([(lap, "hard" if lap % 2 else "soft") for lap in range(1, MIAMI.laps)])
    r = finish([sensible, silly])
    assert r[silly.label]["avg_position"] > 18
    assert r[silly.label]["points_finish"] == 0


def test_a_stop_costs_the_pit_loss():
    cars = [Car("You", 0.0, "hard", 0)]
    kw = dict(track=MIAMI, current_lap=1, total_laps=10, n_sim=400, sc_chance=0, retirements=False)
    stay = simulate(cars, [Plan()], **kw)["time"].mean()
    # Stopping on the last possible lap barely changes tyre wear.
    stop = simulate(cars, [Plan([(9, "hard")])], **kw)["time"].mean()
    assert stop - stay == pytest.approx(MIAMI.pit_loss_s, abs=1.0)


def test_starting_further_back_finishes_further_back():
    plan = Plan([(25, "hard")])
    front = finish([plan], position=2, gap=0.5)[plan.label]
    back = finish([plan], position=18, gap=7.0)[plan.label]
    assert front["avg_position"] + 10 < back["avg_position"]


def test_bigger_gap_and_slower_car_hurt():
    plan = Plan([(40, "hard")])
    kw = dict(lap=30, age=10)
    near = finish([plan], gap=5.0, **kw)[plan.label]
    slow = finish([plan], gap=5.0, pace=0.4, **kw)[plan.label]
    assert slow["avg_position"] > near["avg_position"] + 1


def test_track_changes_the_plan():
    car = Car("You", 0, "medium", 0)
    plans = {n: find_plans(car, t, 1, t.laps)[0] for n, t in TRACKS.items()}
    assert len({p.label for p, _ in plans.values()}) > 5


def test_found_plan_beats_nearby_plans_on_time():
    car = Car("You", 0, "medium", 0)
    options = find_plans(car, MIAMI, 1, MIAMI.laps)
    one_stop = next(p for p, _ in options if len(p.stops) == 1)
    lap, tyre = one_stop.stops[0]
    kw = dict(track=MIAMI, current_lap=1, total_laps=MIAMI.laps, n_sim=100, sc_chance=0, retirements=False)
    best = simulate([car], [one_stop], **kw)["time"].mean()
    for other in (lap - 8, lap + 8):
        assert simulate([car], [Plan([(other, tyre)])], **kw)["time"].mean() > best


@pytest.mark.parametrize("name", list(TRACKS))
def test_found_plans_are_legal_everywhere(name):
    track = TRACKS[name]
    for lap in (1, track.laps // 2, track.laps - 12):
        car = Car("You", 0, "medium", lap - 1)
        plans = find_plans(car, track, lap, track.laps)
        assert plans
        for plan, _ in plans:
            assert validate_plan(plan, car, lap, track.laps) is None


def test_bad_plans_are_rejected():
    car = Car("You", 0, "medium", 5)
    check = lambda *stops: validate_plan(Plan(list(stops)), car, 20, 57)
    assert check((30, "hard")) is None
    assert "lap 20" in check((10, "hard"))
    assert "lap 20" in check((57, "hard"))
    assert "order" in check((40, "hard"), (30, "soft"))
    assert "order" in check((30, "hard"), (30, "soft"))
    assert "compounds" in check()
    assert "compounds" in check((30, "medium"))
    assert "Tyres" in check((30, "wet"))
    car.used_two_compounds = True
    assert check() is None


def test_positions_are_a_full_ranking_and_seeded():
    car = Car("You", 1.6, "medium", 0)
    grid = default_grid(car, 5, 1)
    plans = [Plan([(25, "hard")])] * len(grid)
    run = lambda seed: simulate(grid, plans, MIAMI, 1, MIAMI.laps, n_sim=50, sc_chance=1.0, seed=seed)
    a, b, c = run(1), run(1), run(2)
    assert (np.sort(a["position"], axis=1) == np.arange(1, 23)).all()
    assert (a["position"] == b["position"]).all()
    assert (a["position"] != c["position"]).any()
    assert np.isfinite(a["time"]).all()


def test_safety_car_brings_the_field_together():
    cars = [Car("A", 0, "hard", 0, used_two_compounds=True), Car("B", 60, "hard", 0, used_two_compounds=True)]
    gap = lambda sc: np.diff(simulate(cars, [Plan(), Plan()], MIAMI, 40, 57, 200, sc, retirements=False)["time"], axis=1).mean()
    assert gap(1.0) < 15 < gap(0.0)


def test_too_close():
    a = {"positions": np.array([3, 4, 5, 4] * 50)}
    assert too_close(a, a)
    assert not too_close(a, {"positions": a["positions"] + 2})


def test_retired_cars_rank_last():
    car = Car("You", 1.6, "medium", 0)
    grid = default_grid(car, 5, 1)
    out = simulate(grid, [Plan([(25, "hard")])] * 22, MIAMI, 1, MIAMI.laps, n_sim=300)
    retired = out["time"] > 1e5
    assert 0.10 < retired.mean() < 0.18
    n_running = (~retired).sum(axis=1)[:, None]
    assert (out["position"][retired] > np.broadcast_to(n_running, retired.shape)[retired]).all()
