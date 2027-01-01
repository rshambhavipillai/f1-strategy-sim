"""Streamlit dashboard: compare pit stop strategies for the rest of a race."""

import sys
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from race_engine import (  # noqa: E402
    COMPOUNDS, Car, Plan, compare, default_grid, find_plans, too_close, validate_plan,
)
from races import accuracy, cars_at, load_race, race_names, real_plan  # noqa: E402
from tracks import TRACKS  # noqa: E402

COMPOUND_COLOURS = {"Soft": "#ef7d78", "Medium": "#f0c94a", "Hard": "#c3c7ce"}
BAR_COLOUR = "#2a78d6"
YOU = "You"


@st.cache_data(show_spinner="Simulating the race...", max_entries=200)
def run(track_name, laps, cars, player, plans, current_lap, n_sim, sc_chance):
    """cars and plans are plain tuples so that Streamlit can cache on them."""
    track = replace(TRACKS[track_name], laps=laps)
    return compare(
        [Car(*c) for c in cars], player, [Plan(list(p)) for p in plans],
        track, current_lap, track.laps, n_sim, sc_chance,
    )


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def stints(plan, car, current_lap, total_laps):
    """Rows of (first lap, last lap, compound) for the stint chart."""
    rows, first, compound = [], current_lap, car.compound
    for lap, new in plan.stops:
        rows.append((first, lap, compound))
        first, compound = lap + 1, new
    rows.append((first, total_laps, compound))
    return rows


st.set_page_config(page_title="F1 Strategy Simulator", page_icon="🏎️", layout="wide")
st.title("🏎️ F1 Strategy Simulator")
st.markdown("Set up the race, and see which pit stop plan is likely to finish highest.")

strategy_tab, accuracy_tab = st.tabs(["Strategy", "How accurate is it?"])

with accuracy_tab:
    acc = accuracy()
    rows = acc["rows"]
    st.markdown(
        f"The simulator was tested on **{len(acc['races'])} races from 2026 that it had not seen**. "
        "At four points in each race it predicted where every running car would finish. "
        "The comparison is the simplest guess: everyone finishes where they are now."
    )
    st.dataframe(
        pd.DataFrame([{
            "Predicted from": r["when"],
            "Simulator: places off": r["simulator"],
            "Simple guess: places off": r["hold"],
            "Finished inside the predicted 8 in 10 range": f"{r['range80']:.0%}",
        } for r in rows]),
        hide_index=True, width="stretch",
    )
    st.markdown(
        "Lower is better for places off. The last column should be close to 80%, and it includes cars that retired.\n\n"
        "**Known weak spots**\n"
        "- Win chances above 50% were too confident in the test.\n"
        "- The test checks finishing positions. It can't prove that a different plan would have "
        "worked better, because each race only happens once.\n"
        "- Rain and penalties are not simulated, and wet races are left out.\n\n"
        f"Races tested: {', '.join(acc['races'])}."
    )

# ----- Race setup -----
actual_plan, finish = None, None
with st.sidebar:
    mode = st.radio("Start from", ["A real 2026 race", "Your own setup"])

    if mode == "A real 2026 race":
        names = race_names()
        race = load_race(names[st.selectbox("Race", list(names), index=len(names) - 1)])
        track = replace(TRACKS[race["track"]], laps=race["laps"])
        laps = [int(lap) for lap in race["states"]]
        done = st.select_slider("Laps completed", laps, laps[len(laps) // 4])
        cars = cars_at(race, done)
        driver = st.selectbox(
            "Driver", [c.name for c in cars],
            format_func=lambda d: f"{d} ({race['drivers'][d]['team']})",
        )
        current_lap = done + 1
        player_index = next(i for i, c in enumerate(cars) if c.name == driver)
        player = cars[player_index]
        behind = f", {player.gap_s:.1f} s behind the leader" if player_index else ""
        st.caption(
            f"{driver} is {ordinal(player_index + 1)}{behind}, "
            f"on {player.compound} tyres that are {player.tyre_age} laps old."
        )
        actual_plan = real_plan(race, driver, done)
        finish = race["drivers"][driver]["finish"]
    else:
        track = TRACKS[st.selectbox("Track", list(TRACKS), index=list(TRACKS).index("Bahrain"))]
        st.caption(f"{track.laps} laps. A normal pit stop costs about {track.pit_loss_s:.0f} s.")
        current_lap = st.slider("Current lap", 1, track.laps - 1, 1)

        st.header("Your car")
        position = st.slider("Position", 1, 22, 5)
        gap = 0.0
        if position > 1:
            spread = 0.4 if current_lap == 1 else 2.0
            gap = st.number_input("Gap to leader (seconds)", 0.0, 150.0, round((position - 1) * spread, 1), 0.5)
        compound = st.selectbox("Tyres fitted", COMPOUNDS, index=1, format_func=str.capitalize)
        tyre_age = st.number_input("Tyre age (laps)", 0, 80, current_lap - 1)
        used_two = st.checkbox(
            "Already used two compounds",
            help="A dry race needs two different compounds. Tick this if you have already run a second one.",
        )
        pace = st.slider(
            "Your pace against the cars around you (s per lap)", -0.5, 0.5, 0.0, 0.05,
            help="Negative means you are faster.",
        )
        player = Car(YOU, gap, compound, int(tyre_age), pace, used_two)

    st.header("Simulation")
    sc_chance = st.slider("Chance of a safety car", 0, 100, 50, 5, format="%d%%",
                          help="About half of the 2025 and 2026 races had one.") / 100
    n_sim = st.select_slider("Simulated races", [200, 500, 1000, 2000], 500)

strategy_tab.__enter__()   # everything below goes in the first tab

# ----- Rivals -----
if mode == "Your own setup":
    grid = default_grid(player, position, current_lap)
    with st.expander("Rivals (optional)"):
        st.caption(
            "Rivals start as a typical field on the same tyres as you. "
            "Edit any row to match a real race. Pace is seconds per lap, and negative is faster."
        )
        edited = st.data_editor(
            pd.DataFrame([vars(c) for c in grid if c.name != YOU]),
            hide_index=True, width="stretch",
            column_config={
                "name": st.column_config.TextColumn("Car", required=True),
                "gap_s": st.column_config.NumberColumn("Gap to leader (s)", min_value=0.0, required=True),
                "compound": st.column_config.SelectboxColumn("Tyres", options=COMPOUNDS, required=True),
                "tyre_age": st.column_config.NumberColumn("Tyre age", min_value=0, max_value=80, step=1, required=True),
                "pace_s": st.column_config.NumberColumn("Pace", min_value=-5.0, max_value=5.0, required=True),
                "used_two_compounds": st.column_config.CheckboxColumn("Used two compounds"),
            },
        )
    cars = [player] + [
        Car(r.name_, float(r.gap_s), r.compound, int(r.tyre_age), float(r.pace_s), bool(r.used_two_compounds))
        for r in edited.rename(columns={"name": "name_"}).itertuples()
    ]
    player_index = 0

# ----- Plans -----
plans = [p for p, _ in find_plans(player, track, current_lap, track.laps)]

if actual_plan and actual_plan not in plans and not validate_plan(actual_plan, player, current_lap, track.laps):
    plans.append(actual_plan)

with st.expander("Add your own plan"):
    n_stops = st.radio("Stops", [0, 1, 2, 3], horizontal=True, index=0)
    st.caption("Choose at least one stop to compare your plan with the suggested ones.")
    own = []
    for i in range(n_stops):
        left, right = st.columns(2)
        remaining = track.laps - current_lap
        default = min(track.laps - 1, current_lap + round(remaining * (i + 1) / (n_stops + 1)))
        lap = left.number_input(f"Stop {i + 1}: pit at the end of lap", current_lap, track.laps - 1, default)
        tyre = right.selectbox(f"Stop {i + 1}: change to", COMPOUNDS, index=2, format_func=str.capitalize)
        own.append((int(lap), tyre))
    own_plan = Plan(own) if own else None
    if own_plan:
        problem = validate_plan(own_plan, player, current_lap, track.laps)
        if problem:
            st.warning(problem)
            own_plan = None
        elif own_plan not in plans:
            plans.append(own_plan)

if not plans:
    st.warning(
        "There aren't enough laps left to plan a stop here. "
        "If you have already run two compounds, tick the box in the sidebar."
    )
    st.stop()

results = run(
    track.name, track.laps,
    tuple(tuple(vars(c).values()) for c in cars), player_index,
    tuple(tuple(p.stops) for p in plans),
    current_lap, n_sim, sc_chance,
)
for r in results:
    r["label"] = r["plan"].label
    if own_plan == r["plan"]:
        r["label"] += " (yours)"
    if actual_plan is not None and actual_plan == r["plan"]:
        r["label"] += " (what they did)"

# ----- Recommendation -----
best = results[0]
if len(results) > 1 and too_close(best, results[1]):
    st.info(f"**Too close to call:** {best['label']} or {results[1]['label']}. "
            "They finish in almost the same place on average.")
else:
    st.success(f"**Best plan: {best['label'][0].lower() + best['label'][1:]}**")

for col, (name, value) in zip(st.columns(5), [
    ("Likely finish", f"{ordinal(best['likely_low'])} to {ordinal(best['likely_high'])}"),
    ("Win", f"{best['win']:.0%}"),
    ("Podium", f"{best['podium']:.0%}"),
    ("Points finish", f"{best['points_finish']:.0%}"),
    ("Retires", f"{best['retires']:.0%}"),
]):
    col.metric(name, value)

if finish is not None:
    st.caption(f"What really happened: {driver} finished {ordinal(finish)}. "
               f"Real stops from here: {actual_plan.label[0].lower() + actual_plan.label[1:]}.")
elif actual_plan is not None:
    st.caption(f"What really happened: {driver} did not finish.")

labels = [r["label"] for r in results]

st.subheader("The plans")
rows = pd.DataFrame([
    {"Plan": r["label"], "Start": first - 1, "End": last, "Tyres": c.capitalize(),
     "Laps": last - first + 1, "Middle": (first - 1 + last) / 2}
    for r in results
    for first, last, c in stints(r["plan"], player, current_lap, track.laps)
])
base = alt.Chart(rows).encode(y=alt.Y("Plan:N", sort=labels, title=None, axis=alt.Axis(labelLimit=320)))
bars = base.mark_bar(size=26, cornerRadius=4, stroke="white", strokeWidth=2).encode(
    x=alt.X("Start:Q", title="Lap", scale=alt.Scale(domain=[current_lap - 1, track.laps], nice=False)),
    x2="End:Q",
    color=alt.Color("Tyres:N", legend=alt.Legend(orient="top", title=None),
                    scale=alt.Scale(domain=list(COMPOUND_COLOURS), range=list(COMPOUND_COLOURS.values()))),
    tooltip=["Plan", "Tyres", "Laps"],
)
text = base.mark_text(color="#1f2329", fontSize=12).encode(
    x="Middle:Q", text=alt.condition("datum.Laps >= 5", "Laps:Q", alt.value("")),
)
st.altair_chart((bars + text).properties(height=48 * len(results) + 60), width="stretch")
st.caption("The number in each bar is the stint length in laps. Likely finish is where the car ends up "
           "in 8 of 10 simulated races that it completes.")

st.dataframe(
    pd.DataFrame([{
        "Plan": r["label"],
        "Average finish": round(r["avg_position"], 1),
        "Likely finish": f"{ordinal(r['likely_low'])} to {ordinal(r['likely_high'])}",
        "Win": f"{r['win']:.0%}",
        "Podium": f"{r['podium']:.0%}",
        "Points finish": f"{r['points_finish']:.0%}",
        "Time vs best plan": f"{r['avg_time'] - best['avg_time']:+.1f} s",
    } for r in results]),
    hide_index=True, width="stretch",
)

st.subheader("Where each plan finishes")
dist = pd.concat([
    pd.Series(r["positions"]).value_counts(normalize=True).rename("Share")
    .rename_axis("Position").reset_index().assign(Plan=r["label"])
    for r in results
])
st.altair_chart(
    alt.Chart(dist).mark_bar(color=BAR_COLOUR, cornerRadiusEnd=4).encode(
        x=alt.X("Position:O", title="Finishing position", scale=alt.Scale(domain=list(range(1, len(cars) + 1))),
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Share:Q", title="Share of races", axis=alt.Axis(format="%", tickCount=3)),
        row=alt.Row("Plan:N", sort=labels, title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start",
                                      labelOrient="top", labelFontSize=13)),
        tooltip=["Plan", "Position", alt.Tooltip("Share:Q", format=".0%")],
    ).properties(height=90, width=760),
)

with st.expander("What these numbers are based on"):
    st.markdown(
        "- Every car's race is simulated lap by lap, with tyre wear, pit stops, traffic, overtaking, "
        "safety cars and retirements.\n"
        "- Tyre wear, pit stop time and overtaking are fitted to the dry races of 2025 and 2026. "
        "Driver pace comes from earlier races and the laps so far.\n"
        "- How sharply worn-out tyres drop off is an assumption.\n"
        "- Rivals follow their own fastest plan. They don't react to what you do.\n"
        "- Rain and penalties are not simulated."
    )

st.divider()
st.caption(
    "This website is unofficial and is not associated in any way with the Formula 1 companies. "
    "Race data from [OpenF1](https://openf1.org), CC BY-NC-SA 4.0, adapted. "
    "F1, FORMULA ONE, FORMULA 1 and GRAND PRIX are trade marks of Formula One Licensing B.V. · "
    "[Source code](https://github.com/rshambhavipillai/f1-strategy-sim)"
)
