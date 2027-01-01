# F1 Strategy Simulator

A free Streamlit app that compares pit stop plans for the rest of a Grand Prix. Pick a
real 2026 race, a lap and a driver, or set up your own race. The app finds the fastest plan for each number
of stops, simulates the race hundreds of times against the whole field, and shows where
each plan is likely to finish.

## Run it

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app_streamlit.py
```

## How it works

| File | What it does |
|---|---|
| `app_streamlit.py` | The page |
| `src/race_engine.py` | Finds plans, simulates the whole field lap by lap, compares results |
| `src/tracks.py` | Laps, pit stop loss, tyre pace and wear, overtaking difficulty per track |
| `src/races.py`, `race_data/` | Real 2026 races: gaps, tyres and driver pace after every lap |
| `calibration/` | Downloads race data, fits the numbers above, and tests the forecasts |

Each car keeps a running race time, so gaps, stops, tyre wear, traffic, safety cars and
retirements all affect where it finishes. Every plan is tested against the same simulated
races, so differences between plans come from the plans and not from luck.

## How accurate is it?

Everything was fitted and tuned on 2025 and the first 12 races of 2026, then tested on 10
later dry races of 2026. The number is how many places off the forecast was on average.

| Predicted from | Simulator | "Everyone stays where they are" |
|---|---|---|
| Lap 1 | 2.74 | 3.07 |
| A quarter in | 2.60 | 3.10 |
| Halfway | 2.03 | 2.28 |
| Three quarters in | 1.42 | 1.47 |

Win chances above 50% were too confident. Rain and penalties are not simulated. After the
test, the shipped numbers were refitted on all dry races of both seasons.

## Update the data after a race

This needs only `pandas` and `numpy`, and OpenF1 is free. Downloads are kept in
`calibration/cache`. Delete `sessions2026.json` there to pick up new races.

```bash
cd calibration
python fetch.py      # download (about 5 minutes the first time)
python tidy.py       # one row per car per lap
python backtest.py   # test on races held back from the fit
python export.py     # refit on everything, write src/tracks.py and race_data/
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Older lap-time model

`src/simulator.py`, `src/strategy_eval.py`, `src/model_train.py`, `src/data_prep.py`,
the `train_model*.py` scripts and `models/lap_time_model.pkl` are the first version.
The app no longer uses them. Its finishing position came from the last lap's time
alone, and a pit stop lap was counted as a 21 second lap, so more stops looked faster.

## Data licence

`race_data/` and the fitted numbers in `src/tracks.py` are adapted from
[OpenF1](https://openf1.org), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
They can't be used commercially.

## Notice

This project is unofficial and is not associated in any way with the Formula 1
companies. F1, FORMULA ONE, FORMULA 1 and GRAND PRIX are trade marks of Formula One
Licensing B.V.

**Author:** Shambhavi Pillai
