"""
Race engine: simulates the rest of a race for the whole field.

Every car keeps a running race time. Positions come from those times, so gaps,
pit stops, tyre wear, traffic and safety cars all affect the result.

Lap times are relative to a fresh soft tyre. Fuel burn-off is left out because
it is the same for every strategy and cancels when strategies are compared.

Tyre pace and wear come from each track (see tracks.py) and are fitted to real
races. How well the whole thing predicts results is in race_data/accuracy.json.
"""

from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np

from tracks import Track

COMPOUNDS = ["soft", "medium", "hard"]
LIFE_LAPS = {"soft": 30, "medium": 32, "hard": 43}   # 9 in 10 real stints are shorter
CLIFF_S = 0.02                                       # x (laps over life)^2, assumed

OUT_S = 1e6                # added to a retired car's time
GRID_SIZE = 22
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
LAP_NOISE_S = 0.35         # lap to lap
RACE_PACE_NOISE_S = 0.15   # a car's pace on the day, constant within a race
PIT_NOISE_S = 0.7
FOLLOW_GAP_S = 0.6         # closest a car can follow without passing
SC_LAPS = 6
VSC_LAPS = 3
SC_PIT_FACTOR = 0.65       # share of green-flag pit loss under a safety car
VSC_PIT_FACTOR = 0.83      # and under a virtual safety car
SC_CHANCE = 0.5            # chance of a safety car in a full race
VSC_CHANCE = 0.5           # chance of one in a full race
RETIRE_CHANCE = 0.14       # chance a car fails to finish a full race
SC_REACT_LAPS = 8          # a stop due this soon is brought forward
MIN_STINT = 5
MAX_LATER_STOPS = 4
CHEAP_STOP_GAIN_S = -6.0   # an unplanned safety car stop is taken if it costs no more than 6 s.
                           # Real teams do that to cover each other. Tuned on real stops.
START_GAP_S = 0.4          # between cars on the grid


@dataclass
class Car:
    name: str
    gap_s: float                 # to the leader
    compound: str
    tyre_age: int
    pace_s: float = 0.0          # per lap, vs your car; negative is faster
    used_two_compounds: bool = False


@dataclass
class Plan:
    """Stops still to make: at the end of `lap`, change to `compound`."""
    stops: List[Tuple[int, str]] = field(default_factory=list)

    @property
    def label(self) -> str:
        if not self.stops:
            return "Stay out"
        count = f"{len(self.stops)} stop{'s' if len(self.stops) > 1 else ''}"
        return f"{count}, " + ", ".join(f"lap {lap} {c.capitalize()}" for lap, c in self.stops)


def validate_plan(plan: Plan, car: Car, current_lap: int, total_laps: int) -> Optional[str]:
    """Return a message saying what is wrong with the plan, or None."""
    laps = [lap for lap, _ in plan.stops]
    if any(c not in COMPOUNDS for _, c in plan.stops):
        return f"Tyres must be one of: {', '.join(COMPOUNDS)}."
    if any(lap < current_lap or lap >= total_laps for lap in laps):
        return f"Pit laps must be from lap {current_lap} to lap {total_laps - 1}."
    if any(b <= a for a, b in zip(laps, laps[1:])):
        return "Pit laps must be in increasing order, with no repeats."
    if not car.used_two_compounds and {car.compound} == {car.compound, *(c for _, c in plan.stops)}:
        return "A dry race needs two different tyre compounds. Add a stop for another one."
    return None


def tyre_table(track: Track, max_age: int) -> np.ndarray:
    """Seconds lost per lap against a fresh soft, indexed [compound, tyre age]."""
    age = np.arange(max_age + 1)
    rows = []
    for c, pace, wear in zip(COMPOUNDS, track.pace_s, track.wear_s):
        over = np.maximum(0, age - LIFE_LAPS[c])
        rows.append(pace + wear * age + CLIFF_S * over ** 2)
    return np.array(rows)


def find_plans(car: Car, track: Track, current_lap: int, total_laps: int,
               max_stops: int = 3) -> List[Tuple[Plan, float]]:
    """
    Fastest plan for each number of stops, ignoring traffic, quickest first.
    Returns (plan, seconds lost to tyres and stops).
    """
    n = total_laps - current_lap + 1
    table = tyre_table(track, car.tyre_age + n + 1)
    cum = np.concatenate([np.zeros((3, 1)), np.cumsum(table, axis=1)], axis=1)
    start = COMPOUNDS.index(car.compound)

    def stint(c, age, laps):
        return cum[c, age + laps] - cum[c, age]

    def solve(n_stops):
        best_cost, best_stops = np.inf, None
        for comps in product(range(3), repeat=n_stops):
            if not car.used_two_compounds and set(comps) <= {start}:
                continue
            # cost[k] = cheapest way to have finished k laps with the stops so far
            laps = np.arange(n + 1)
            cost = stint(start, car.tyre_age, laps).astype(float)
            cost[0] = np.inf
            back = []
            for i, c in enumerate(comps):
                new = np.full(n + 1, np.inf)
                prev = np.zeros(n + 1, dtype=int)
                for k in range(MIN_STINT, n + 1):
                    j = np.arange(1, k - MIN_STINT + 1)
                    if len(j) == 0:
                        continue
                    options = cost[j] + track.pit_loss_s + stint(c, 0, k - j)
                    b = int(np.argmin(options))
                    new[k], prev[k] = options[b], j[b]
                cost = new
                back.append(prev)
            if cost[n] < best_cost:
                stops, k = [], n
                for c, prev in zip(reversed(comps), reversed(back)):
                    k = int(prev[k])
                    stops.append((current_lap + k - 1, COMPOUNDS[c]))
                best_cost, best_stops = float(cost[n]), stops[::-1]
        return best_stops, best_cost

    found = []
    for s in range(max_stops + 1):
        stops, cost = solve(s)
        if stops is not None and np.isfinite(cost):
            found.append((Plan(stops), cost))
    return sorted(found, key=lambda pc: pc[1])


@lru_cache(maxsize=64)
def cheap_stops(track: Track, total_laps: int, max_age: int):
    """
    What a stop is worth at any moment, for deciding whether to use a safety car.

    to_go[left, compound, age, two]  fewest seconds lost over the `left` laps still
                                     to run, stopping whenever it pays
    after[left, compound, two]       the stops that go with it on fresh tyres, as
                                     (laps from now, compound), padded with zeros
    """
    table = tyre_table(track, max_age + total_laps + 2)
    n_ages = max_age + total_laps + 1
    to_go = np.zeros((total_laps + 1, 3, n_ages + 1, 2))
    to_go[0, :, :, 0] = np.inf                       # the two-compound rule
    choice = np.full((total_laps + 1, 3, n_ages + 1, 2), -1, dtype=np.int8)
    for left in range(1, total_laps + 1):
        ahead = to_go[left - 1]
        for c in range(3):
            for two in range(2):
                fresh = [ahead[x, 0, two or int(x != c)] for x in range(3)]
                stop = track.pit_loss_s + min(fresh) if left > MIN_STINT else np.inf
                stay = np.append(ahead[c, 1:, two], ahead[c, -1, two])
                to_go[left, c, :, two] = table[c, :n_ages + 1] + np.minimum(stay, stop)
                choice[left, c, :, two] = np.where(stop < stay, int(np.argmin(fresh)), -1)
    after = np.zeros((total_laps + 1, 3, 2, MAX_LATER_STOPS, 2), dtype=int)
    for left in range(1, total_laps + 1):
        for c in range(3):
            for two in range(2):
                for laps in range(1, left):
                    new = choice[left - laps + 1, c, laps - 1, two]
                    if new >= 0:
                        rest = after[left - laps, new, two or int(new != c)]
                        after[left, c, two, 0] = laps, new
                        later = rest[:-1].copy()
                        later[later[:, 0] > 0, 0] += laps
                        after[left, c, two, 1:] = later
                        break
    return to_go, after


def default_grid(player: Car, position: int, current_lap: int) -> List[Car]:
    """
    A plausible field around the player: even gaps, slower towards the back.
    Rivals start on the player's tyre state. The caller can edit any of it.
    """
    cars = []
    for p in range(1, GRID_SIZE + 1):
        if p == position:
            cars.append(player)
            continue
        if p < position:
            gap = player.gap_s * (p - 1) / (position - 1)
        else:
            gap = player.gap_s + (p - position) * max(1.0, 0.1 * current_lap)
        cars.append(Car(f"P{p}", round(gap, 1), player.compound, player.tyre_age,
                        round((p - position) * 0.035, 2), player.used_two_compounds))
    return cars


def simulate(cars: List[Car], plans: List[Plan], track: Track, current_lap: int,
             total_laps: int, n_sim: int = 500, sc_chance: float = 0.5,
             seed: int = 0, jitter: Optional[List[int]] = None,
             retirements: bool = True, record: Optional[List[int]] = None,
             start_spread: Optional[List[float]] = None) -> Dict[str, np.ndarray]:
    """
    Simulate from the start of `current_lap` to the flag.

    jitter[i] is how many laps car i's stops may move either way in each
    simulation. The seed fixes all randomness, so two strategies run with the
    same seed meet the same safety cars, pace and noise.

    start_spread is for a race that has not started: how many places each car may
    be from its place in `cars` once the first corners are over. Gaps are then ignored.

    Returns finishing positions and race times, shaped [n_sim, n_cars].

    record=[3, 40] runs only those simulations again, exactly as they went among
    all n_sim, and also returns every lap, for replays: "times" is shaped
    [n_laps + 1, len(record), n_cars], "pit_cost" and "pit_tyre" [n_laps, len(record), n_cars].
    """
    rng = np.random.default_rng(seed)
    n_cars, n_laps = len(cars), total_laps - current_lap + 1
    table = tyre_table(track, max(c.tyre_age for c in cars) + n_laps + 1)
    to_go, after_stop = cheap_stops(track, total_laps, max(c.tyre_age for c in cars))
    max_stops = max([len(p.stops) for p in plans] + [MAX_LATER_STOPS])

    # Draw everything up front so the plans cannot change the random numbers.
    race_pace = rng.normal(0, RACE_PACE_NOISE_S, (n_sim, n_cars))
    noise = rng.normal(0, LAP_NOISE_S, (n_laps, n_sim, n_cars))
    pit_noise = np.abs(rng.normal(0, PIT_NOISE_S, (n_laps, n_sim, n_cars)))
    pass_draw = rng.random((n_laps, n_sim, n_cars))
    shift = rng.integers(-10_000, 10_001, (n_sim, n_cars)) / 10_000
    never = 10 ** 6
    left = n_laps / total_laps              # chances are for a full race
    race_lap = lambda: rng.integers(current_lap, total_laps + 1, n_sim)
    sc_start = np.where(rng.random(n_sim) < 1 - (1 - sc_chance) ** left, race_lap(), never)
    vsc = VSC_CHANCE if sc_chance > 0 else 0
    vsc_start = np.where(rng.random(n_sim) < 1 - (1 - vsc) ** left, race_lap(), never)
    out_lap = np.where(
        rng.random((n_sim, n_cars)) < 1 - (1 - RETIRE_CHANCE) ** left,
        rng.integers(current_lap, total_laps + 1, (n_sim, n_cars)), never)
    if not retirements:
        out_lap[:] = never

    start = np.tile([c.gap_s for c in cars], (n_sim, 1)).astype(float)
    if start_spread is not None:
        place = np.arange(n_cars) + rng.normal(0, 1, (n_sim, n_cars)) * np.array(start_spread)
        start = place.argsort(axis=1).argsort(axis=1) * START_GAP_S

    if record is not None:
        start = start[record]
        race_pace, shift, out_lap = race_pace[record], shift[record], out_lap[record]
        noise, pit_noise, pass_draw = noise[:, record], pit_noise[:, record], pass_draw[:, record]
        sc_start, vsc_start, n_sim = sc_start[record], vsc_start[record], len(record)
    sims = np.arange(n_sim)[:, None]

    stop_lap = np.full((n_sim, n_cars, max_stops + 1), never)
    stop_tyre = np.zeros((n_sim, n_cars, max_stops + 1), dtype=int)
    for i, plan in enumerate(plans):
        move = np.rint(shift[:, i] * (jitter[i] if jitter else 0)).astype(int)
        for s, (lap, compound) in enumerate(plan.stops):
            stop_lap[:, i, s] = np.clip(lap + move, current_lap, total_laps - 1)
            stop_tyre[:, i, s] = COMPOUNDS.index(compound)

    time = start
    time += np.arange(n_cars) * 1e-6        # stable order for equal gaps
    tyre = np.tile([COMPOUNDS.index(c.compound) for c in cars], (n_sim, 1))
    age = np.tile([c.tyre_age for c in cars], (n_sim, 1))
    two = np.tile([c.used_two_compounds for c in cars], (n_sim, 1)).astype(int)
    pace = np.array([c.pace_s for c in cars]) + race_pace
    next_stop = np.zeros((n_sim, n_cars), dtype=int)
    made = np.zeros((n_sim, n_cars), dtype=int)
    order = np.argsort(time, axis=1)
    cars_idx = np.arange(n_cars)
    times, pit_cost, pit_tyre = [time.astype(np.float32)], [], []

    for i in range(n_laps):
        lap = current_lap + i
        under_sc = (lap >= sc_start) & (lap < sc_start + SC_LAPS)
        sc = under_sc[:, None]
        slow = sc | ((lap >= vsc_start) & (lap < vsc_start + VSC_LAPS))[:, None]

        if (lap == sc_start).any():         # the field bunches up
            ranked = np.take_along_axis(time, order, axis=1)
            bunched = ranked[:, :1] + np.minimum(ranked - ranked[:, :1], np.arange(n_cars) * 1.0)
            bunched = np.where(ranked >= OUT_S, ranked, bunched)     # retired cars stay out
            rows = lap == sc_start
            packed = np.empty_like(time)
            np.put_along_axis(packed, order, bunched, axis=1)
            time[rows] = packed[rows]

        lap_time = table[tyre, age] + pace + noise[i]
        lap_time = np.where(slow, 0.0, lap_time)   # everyone laps at the same speed

        before = np.take_along_axis(time, order, axis=1)
        after = before + np.take_along_axis(lap_time, order, axis=1)
        draw = np.take_along_axis(pass_draw[i], order, axis=1)
        # Front to back: a car that catches the one ahead passes or is held up.
        for k in range(1, n_cars):
            ahead = after[:, k - 1]
            faster_by = (before[:, k] - before[:, k - 1]) - (after[:, k] - ahead)
            caught = after[:, k] < ahead + FOLLOW_GAP_S
            chance = np.clip(faster_by / track.overtake_delta_s, 0, 1) * 0.8
            passes = caught & ~slow[:, 0] & (draw[:, k] < chance)
            held = caught & ~passes
            after[held, k] = ahead[held] + np.where(under_sc[held], 1.0, FOLLOW_GAP_S)
            # A passed car drops in behind the car that went through.
            if passes.any():
                fast = np.minimum(after[passes, k], ahead[passes] - 0.1)
                after[passes, k] = after[passes, k - 1]
                after[passes, k - 1] = fast
                swap = order[passes, k].copy()
                order[passes, k] = order[passes, k - 1]
                order[passes, k - 1] = swap
        np.put_along_axis(time, order, after, axis=1)
        age += 1

        due = stop_lap[sims, cars_idx, next_stop]
        bring_forward = slow & (due < never) & (due - lap <= SC_REACT_LAPS)
        pits = ((due <= lap) | bring_forward) & (lap < total_laps)
        new_tyre = stop_tyre[sims, cars_idx, next_stop]
        factor = np.where(sc, SC_PIT_FACTOR, np.where(slow, VSC_PIT_FACTOR, 1.0))
        # A stop that isn't planned is taken when the slow field makes it cheap enough.
        if slow.any() and total_laps - lap >= MIN_STINT:
            rest = to_go[total_laps - lap]
            fresh = np.stack([rest[c, 0, np.maximum(two, tyre != c)] for c in range(3)])
            gain = rest[tyre, age, two] - fresh.min(axis=0) - track.pit_loss_s * factor
            extra = slow & ~pits & (gain > CHEAP_STOP_GAIN_S) & (out_lap > lap)
            if extra.any():
                s, c = np.nonzero(extra)
                new = fresh.argmin(axis=0)[s, c]
                later = after_stop[total_laps - lap, new, np.maximum(two[s, c], new != tyre[s, c])]
                stop_lap[s, c] = never
                stop_lap[s, c, :MAX_LATER_STOPS] = np.where(later[..., 0] > 0, lap + later[..., 0], never)
                stop_tyre[s, c, :MAX_LATER_STOPS] = later[..., 1]
                new_tyre[s, c], next_stop[s, c] = new, -1
                pits = pits | extra
        cost = track.pit_loss_s * factor + pit_noise[i]
        time = np.where(pits, time + cost, time)
        two = np.where(pits & (new_tyre != tyre), 1, two)
        tyre = np.where(pits, new_tyre, tyre)
        age = np.where(pits, 0, age)
        next_stop = next_stop + pits
        made += pits & (out_lap > lap)
        # A retired car drops behind everyone. Earlier retirements rank lower.
        time = np.where(out_lap == lap, OUT_S * (total_laps + 2 - lap) + time % OUT_S, time)
        order = np.argsort(time, axis=1, kind="stable")
        if record is not None:
            times.append(time.astype(np.float32))
            pit_cost.append(np.where(pits, cost, 0).astype(np.float32))
            pit_tyre.append(np.where(pits, tyre, -1).astype(np.int8))

    position = np.empty_like(order)
    np.put_along_axis(position, order, np.arange(1, n_cars + 1)[None, :], axis=1)
    out = {"position": position, "time": time, "stops": made}
    if record is not None:
        out.update(times=np.array(times), pit_cost=np.array(pit_cost), pit_tyre=np.array(pit_tyre),
                   sc_start=sc_start, vsc_start=vsc_start)
    return out


def compare(cars: List[Car], player: int, plans: List[Plan], track: Track,
            current_lap: int, total_laps: int, n_sim: int = 500,
            sc_chance: float = 0.5, seed: int = 0,
            start_spread: Optional[List[float]] = None) -> List[dict]:
    """
    Simulate each plan for the player against the same rivals and randomness.
    Rivals follow their own fastest plan, with stop laps varying by up to 4.
    Any car, the player's included, may also take a cheap stop under a safety car.
    Results are sorted by average finishing position, best first.
    Each result has a "replay" function: give it a list of simulation numbers
    and it returns simulate()'s recording of them.
    """
    cache = {}
    rival_plans = []
    for c in cars:
        key = (c.compound, c.tyre_age, c.used_two_compounds)
        if key not in cache:
            options = find_plans(c, track, current_lap, total_laps, max_stops=2)
            cache[key] = options[0][0] if options else Plan()
        rival_plans.append(cache[key])

    points = np.array(POINTS + [0] * max(0, len(cars) - len(POINTS)))
    jitter = [0 if i == player else 4 for i in range(len(cars))]
    results = []
    for plan in plans:
        field_plans = list(rival_plans)
        field_plans[player] = plan
        run = partial(simulate, cars, field_plans, track, current_lap, total_laps,
                      n_sim, sc_chance, seed, jitter, start_spread=start_spread)
        out = run()
        pos, time = out["position"][:, player], out["time"][:, player]
        running = time < OUT_S
        done = pos[running] if running.any() else pos
        results.append({
            "plan": plan,
            "positions": pos,
            "field": out["position"],
            "field_ran": out["time"] < OUT_S,
            "avg_position": float(pos.mean()),
            "likely_low": int(np.percentile(done, 10)),
            "likely_high": int(np.percentile(done, 90)),
            "win": float((pos == 1).mean()),
            "podium": float((pos <= 3).mean()),
            "points_finish": float((pos <= 10).mean()),
            "avg_points": float(points[pos - 1].mean()),
            "retires": float(1 - running.mean()),
            "avg_time": float(time[running].mean()) if running.any() else float("nan"),
            "times": time,
            "replay": lambda sims, run=run: run(record=sims),
        })
    return sorted(results, key=lambda r: (r["avg_position"], r["avg_time"]))


def too_close(a: dict, b: dict) -> bool:
    """True if the gap between two results is within simulation noise."""
    diff = b["positions"] - a["positions"]      # paired: same seed
    stderr = diff.std() / np.sqrt(len(diff))
    return bool(abs(diff.mean()) < max(0.1, 2 * stderr))
