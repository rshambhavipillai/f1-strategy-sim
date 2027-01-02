"""
Turns a question from the page into everything the page draws.

answer(ask, grids) is the only entry point. `ask` comes from the browser, so every
value is checked here and replaced with a sensible one if it is out of range.
`grids` holds qualifying results of races still to come, if the host has any.
The result is plain JSON, which lets the same page run in Streamlit or anywhere
else that can run this file.
"""

import json
from dataclasses import replace
from datetime import date
from functools import lru_cache

import numpy as np

from race_engine import (
    COMPOUNDS, GRID_SIZE, OUT_S, SC_CHANCE, SC_LAPS, START_GAP_S, VSC_LAPS, Car, Plan,
    compare, default_grid, find_plans, too_close, validate_plan,
)
from races import DATA, accuracy, cars_at, load_race, race_names, real_plan, season
from tracks import TRACKS, Track

YOU = "YOU"
SIMS = [200, 500, 1000, 2000]


def _num(value, low, high, default, kind=float):
    try:
        value = float(value)
        return kind(min(max(value, low), high)) if np.isfinite(value) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _pick(value, options, default):
    return value if isinstance(value, str) and value in options else default


@lru_cache(maxsize=None)
def circuits() -> dict:
    """Track name to outline: points one equal time step apart, from the start line."""
    return json.loads((DATA / "circuits.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def real_laps(slug: str) -> dict:
    return json.loads((DATA / "replays" / f"{slug}.json").read_text(encoding="utf-8"))


def _real_setup(ask):
    slugs = list(race_names().values())
    slug = _pick(ask.get("race"), slugs, slugs[-1])
    race = load_race(slug)
    track = replace(TRACKS[race["track"]], laps=race["laps"])
    laps = [int(lap) for lap in race["states"]]
    wanted = _num(ask.get("done"), laps[0], laps[-1], laps[len(laps) // 4], int)
    done = min(laps, key=lambda lap: abs(lap - wanted))
    cars = cars_at(race, done)
    names = [c.name for c in cars]
    driver = _pick(ask.get("driver"), names, names[0])
    clean = {"mode": "real", "race": slug, "done": done, "driver": driver}
    return clean, track, done + 1, cars, names.index(driver), race


def _own_setup(ask):
    track = TRACKS[_pick(ask.get("track"), TRACKS, "Bahrain")]
    lap = _num(ask.get("lap"), 1, track.laps - 1, 1, int)
    position = _num(ask.get("position"), 1, GRID_SIZE, 5, int)
    usual_gap = round((position - 1) * (0.4 if lap == 1 else 2.0), 1)
    gap = 0.0 if position == 1 else _num(ask.get("gap"), 0, 150, usual_gap)
    compound = _pick(ask.get("compound"), COMPOUNDS, "medium")
    age = _num(ask.get("age"), 0, 80, lap - 1, int)
    two, pace = bool(ask.get("two")), _num(ask.get("pace"), -0.5, 0.5, 0.0)
    player = Car(YOU, gap, compound, age, pace, two)
    cars = default_grid(player, position, lap)
    rivals = ask.get("rivals")
    if isinstance(rivals, list) and rivals:
        cars, seen = [player], {YOU}
        for i, r in enumerate(rivals[:GRID_SIZE - 1]):
            r = r if isinstance(r, dict) else {}
            name = str(r.get("name") or f"Car {i + 1}")[:12]
            while name in seen:
                name += "*"
            seen.add(name)
            cars.append(Car(name, _num(r.get("gap"), 0, 300, 0.0), _pick(r.get("compound"), COMPOUNDS, compound),
                            _num(r.get("age"), 0, 80, age, int), _num(r.get("pace"), -5, 5, 0.0), bool(r.get("two"))))
        cars.sort(key=lambda c: c.gap_s)
        lead = cars[0].gap_s
        cars = [replace(c, gap_s=c.gap_s - lead) for c in cars]
    else:
        rivals = None
    clean = {"mode": "own", "track": track.name, "lap": lap, "position": position, "gap": gap,
             "compound": compound, "age": age, "two": two, "pace": pace, "rivals": rivals}
    return clean, track, lap, cars, next(i for i, c in enumerate(cars) if c.name == YOU), None


def _typical_track(race) -> Track:
    """A circuit with no race data yet: the average of the others."""
    some = [t for t in TRACKS.values() if t.overtake_delta_s < 5]        # Monaco is like no other
    mean = lambda get: tuple(float(v) for v in np.mean([get(t) for t in some], axis=0))
    return Track(race["track"], race["laps"], float(np.mean([t.pit_loss_s for t in some])), race["lap_s"],
                 mean(lambda t: t.pace_s), mean(lambda t: t.wear_s), float(np.mean([t.overtake_delta_s for t in some])))


def coming_races(today=None) -> list:
    """Races of the season that have not been run."""
    today = str(today or date.today())
    return [r for r in season()["races"] if r["date"] >= today]


def _next_setup(ask, grids):
    """A race that has not started: everybody's usual pace, and a grid if there is one."""
    races, info = coming_races(), season()
    race = next((r for r in races if r["slug"] == ask.get("race")), races[0])
    track = TRACKS.get(race["track"]) or _typical_track(race)
    drivers = {d["name"]: d for d in info["drivers"]}
    expected = sorted(drivers, key=lambda n: drivers[n]["pace"])

    def full(grid):
        """A grid that names every driver once, or None."""
        if not isinstance(grid, list) or not grid:
            return None
        known = list(dict.fromkeys(n for n in grid if isinstance(n, str) and n in drivers))
        return known + [n for n in expected if n not in known] if len(known) > 1 else None

    yours, real = full(ask.get("grid")), full((grids or {}).get(race["slug"]))
    order = list(yours or real or expected)
    driver = _pick(ask.get("driver"), order, order[0])
    start = _num(ask.get("start"), 1, len(order), None, int)
    if start:
        order.remove(driver)
        order.insert(start - 1, driver)
    sure = bool(yours or real)
    model = info["before"]["grid" if sure else "none"]
    spread = [info["before"]["grid"]["spread"] if start and n == driver else model["spread"] for n in order]
    scale = track.lap_s / 90
    pace = {n: (model["a"] * drivers[n]["pace"] + model["b"] * (i - len(order) / 2)) * scale for i, n in enumerate(order)}
    best = min(COMPOUNDS, key=lambda c: min(cost for _, cost in find_plans(Car("", 0, c, 0), track, 1, track.laps)))
    mine = _pick(ask.get("compound"), COMPOUNDS, best)
    cars = [Car(n, round(i * START_GAP_S, 1), mine if n == driver else best, 0, round(pace[n], 2))
            for i, n in enumerate(order)]
    clean = {"mode": "next", "race": race["slug"], "driver": driver, "compound": mine, "start": start, "grid": yours}
    extra = {"date": race["date"], "gridFrom": "you" if yours else "qualifying" if real else "pace",
             "basis": info["basis"], "typical": race["track"] not in TRACKS, "teams": {n: d["team"] for n, d in drivers.items()}, "spread": spread}
    return clean, track, 1, cars, order.index(driver), extra


def _own_plan(ask):
    stops = ask.get("plan")
    if not isinstance(stops, list) or not stops:
        return None
    try:
        plan = Plan([(int(lap), str(tyre)) for lap, tyre in stops[:4]])
    except (TypeError, ValueError, OverflowError):
        return None
    return plan if all(tyre in COMPOUNDS for _, tyre in plan.stops) else None


def _lap_lengths(gaps, slow, lap_s):
    """
    Seconds to show for each lap. The engine only tracks differences between
    cars, so the replay adds the track's lap time, and a slower one behind a
    safety car. A lap in which the field closes up is stretched, so that the
    cars at the back catch up instead of jumping forward.
    """
    closing = np.nan_to_num(np.nanmax(gaps[:, :-1] - gaps[:, 1:], axis=(0, 2)), nan=0.0)
    slowest = np.array([{"sc": 1.4, "vsc": 1.25}.get(s, 1.0) for s in slow]) * lap_s
    return np.maximum(slowest, closing + 0.8 * lap_s)


def _bands(slow, first_lap):
    """Runs of safety car laps as [kind, first lap, last lap]."""
    out = []
    for i, kind in enumerate(slow):
        if kind and out and out[-1][0] == kind and out[-1][2] == first_lap + i - 1:
            out[-1][2] = first_lap + i
        elif kind:
            out.append([kind, first_lap + i, first_lap + i])
    return out


def _round_gaps(gaps):
    """[lap, car] to one list per car, cut after the last lap it completed."""
    out = []
    for car in gaps.T:
        done = np.flatnonzero(np.isfinite(car))
        out.append([round(float(v), 1) for v in car[:done[-1] + 1]])
    return out


def _simulated_replay(traces, sim, track, current_lap, title):
    n_laps = track.laps - current_lap + 1
    first = traces[0]
    slow = [None] * n_laps
    for kind, start, length in (("vsc", first["vsc_start"][sim], VSC_LAPS), ("sc", first["sc_start"][sim], SC_LAPS)):
        for lap in range(int(start), min(int(start) + length, track.laps + 1)):
            slow[lap - current_lap] = kind
    gaps = np.array([trace["times"][:, sim] for trace in traces], dtype=float)
    gaps[gaps >= OUT_S] = np.nan
    runs = []
    for trace, g in zip(traces, gaps):
        cost, tyre = trace["pit_cost"][:, sim], trace["pit_tyre"][:, sim]
        runs.append({
            "gaps": _round_gaps(g),
            "stops": [[[current_lap + int(i), COMPOUNDS[tyre[i, c]], round(float(cost[i, c]), 1)]
                       for i in np.flatnonzero(tyre[:, c] >= 0) if np.isfinite(g[i + 1, c])]
                      for c in range(g.shape[1])],
            "out": [bool(np.isnan(g[-1, c])) for c in range(g.shape[1])],
            "finish": [int(p) for p in trace["position"][sim]],
        })
    return {"title": title, "laps": [round(float(v), 1) for v in _lap_lengths(gaps, slow, track.lap_s)],
            "slow": _bands(slow, current_lap), "runs": runs}


def _replays(results, player, track, current_lap):
    positions = np.array([r["positions"] for r in results])
    ran = np.all([r["times"] < OUT_S for r in results], axis=0)
    if not ran.any():
        ran[:] = True
    middle = np.array([np.median(p[ran]) for p in positions])[:, None]
    best, off = results[0], np.abs(positions - middle).sum(axis=0) + np.where(ran, 0, 1e6)
    chosen = [("Typical race", int(np.argmin(off)))]
    for title, target in (("Goes well", best["likely_low"]), ("Goes badly", best["likely_high"])):
        miss = np.abs(positions[0] - target) + np.where(ran, 0, 1e6)
        miss[[s for _, s in chosen]] = 1e6
        sim = int(np.argmin(miss))
        if positions[0][sim] != positions[0][chosen[0][1]]:
            chosen.append((title, sim))
    traces = [r["replay"]([sim for _, sim in chosen]) for r in results]
    return [_simulated_replay(traces, i, track, current_lap, title) for i, (title, _) in enumerate(chosen)]


def _real_replay(race, slug, cars, done, track):
    data = real_laps(slug)
    n = track.laps
    x = np.full((n - done + 1, len(cars)), np.nan)
    for c, car in enumerate(cars):
        for lap, t in enumerate(data["x"].get(car.name, []), start=1):
            if done <= lap <= n and t is not None:
                x[lap - done, c] = t
    for col in x.T:                              # a few crossings are missing from the data
        known = np.flatnonzero(np.isfinite(col))
        if len(known):
            inside = np.arange(known[0], known[-1] + 1)
            col[inside] = np.interp(inside, known, col[known])
    gaps = x - np.nanmin(x, axis=1, keepdims=True)
    slow = [data["slow"].get(str(lap)) for lap in range(done + 1, n + 1)]
    finish = [race["drivers"][c.name]["finish"] for c in cars]
    return {
        "title": "What really happened",
        "laps": [round(float(v), 1) for v in _lap_lengths(gaps[None], slow, track.lap_s)],
        "slow": _bands(slow, done + 1),
        "runs": [{
            "gaps": _round_gaps(gaps),
            "stops": [[[lap, tyre, track.pit_loss_s] for lap, tyre in race["stops"][c.name] if lap > done] for c in cars],
            "out": [f is None for f in finish],
            "finish": finish,
        }],
    }


def _forecast(result, cars):
    """Every car's chances, in the races simulated for one plan."""
    rows = []
    for i, car in enumerate(cars):
        pos, ran = result["field"][:, i], result["field_ran"][:, i]
        done = pos[ran] if ran.any() else pos
        rows.append({"car": i, "win": round(float((pos == 1).mean()), 4), "podium": round(float((pos <= 3).mean()), 4),
                     "points": round(float((pos <= 10).mean()), 4),
                     "low": int(np.percentile(done, 10)), "high": int(np.percentile(done, 90)),
                     "average": float(pos.mean())})
    return sorted(rows, key=lambda r: (-round(r["win"], 2), r["average"]))


def answer(ask=None, grids=None) -> dict:
    ask = ask if isinstance(ask, dict) else {}
    mode, race, coming = ask.get("mode"), None, None
    if mode == "next" and coming_races():
        clean, track, current_lap, cars, player, coming = _next_setup(ask, grids)
    else:
        setup = _own_setup if mode == "own" else _real_setup
        clean, track, current_lap, cars, player, race = setup(ask)
    me = cars[player]
    usual = round(SC_CHANCE * 100)
    clean["sc"] = None if ask.get("sc") is None else _num(ask["sc"], 0, 100, usual, int)
    sc = usual if clean["sc"] is None else clean["sc"]
    clean["sims"] = ask.get("sims") if ask.get("sims") in SIMS else 500

    plans = [p for p, _ in find_plans(me, track, current_lap, track.laps)]
    real = real_plan(race, me.name, clean["done"]) if race else None
    if real and real not in plans and not validate_plan(real, me, current_lap, track.laps):
        plans.append(real)
    own, problem = _own_plan(ask), None
    if own:
        problem = validate_plan(own, me, current_lap, track.laps)
        if not problem and own not in plans:
            plans.append(own)
    clean["plan"] = [list(s) for s in own.stops] if own else None

    out = {
        "ask": clean, "problem": problem,
        "races": [{"slug": s, "title": t} for t, s in race_names().items()],
        "coming": [{"slug": r["slug"], "title": r["title"]} for r in coming_races()],
        "next": {k: coming[k] for k in ("date", "gridFrom", "basis", "typical")} if coming else None,
        "sc": sc, "forecast": [],
        "tracks": list(TRACKS),
        "lap": current_lap, "laps": track.laps, "you": player,
        "track": {"name": track.name, "lap_s": track.lap_s, "pit_loss_s": track.pit_loss_s,
                  "outline": circuits().get(track.name)},
        "cars": [{"name": c.name, "gap": round(c.gap_s, 1), "compound": c.compound, "age": c.tyre_age,
                  "pace": c.pace_s, "two": c.used_two_compounds,
                  "team": race["drivers"][c.name]["team"] if race else coming["teams"][c.name] if coming else None} for c in cars],
        "doneRange": [int(next(iter(race["states"]))), int(list(race["states"])[-1])] if race else None,
        "finish": race["drivers"][me.name]["finish"] if race else None,
        "realStops": [list(s) for s in real.stops] if real else None,
        "accuracy": accuracy(),
        "plans": [], "replays": [], "tooClose": False,
    }
    if race:
        out["replays"].append(_real_replay(race, clean["race"], cars, clean["done"], track))
    if not plans:
        return out

    results = compare(cars, player, plans, track, current_lap, track.laps,
                      clean["sims"], sc / 100, start_spread=coming["spread"] if coming else None)
    best = results[0]
    out["tooClose"] = len(results) > 1 and too_close(best, results[1])
    out["plans"] = [{
        "stops": [list(s) for s in r["plan"].stops],
        "yours": r["plan"] == own, "real": r["plan"] == real,
        "low": r["likely_low"], "high": r["likely_high"], "average": round(r["avg_position"], 1),
        "win": r["win"], "podium": r["podium"], "points": r["points_finish"], "retires": r["retires"],
        "slower": None if np.isnan(r["avg_time"] - best["avg_time"]) else round(r["avg_time"] - best["avg_time"], 1),
        "spread": [round(float(v), 4) for v in np.bincount(r["positions"], minlength=len(cars) + 1)[1:] / clean["sims"]],
    } for r in results]
    out["forecast"] = _forecast(best, cars)
    out["replays"] = _replays(results, player, track, current_lap) + out["replays"]
    return out
