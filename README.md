# F1 Strategy Simulator

A Streamlit app that compares pit stop plans for the rest of a Grand Prix. You set
the track, lap, position and tyres. The app finds the fastest plan for each number
of stops, simulates the race hundreds of times against 21 rivals, and shows where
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
| `src/tracks.py` | Laps, pit stop loss, tyre wear and overtaking difficulty per track |

Each car keeps a running race time, so gaps, stops, tyre wear, traffic and safety
cars all affect where it finishes. Every plan is tested against the same simulated
races, so differences between plans come from the plans and not from luck.

## What is measured and what is assumed

- **Sourced:** race lengths, and pit stop losses for most tracks. See the notes in
  `src/tracks.py`.
- **Assumed:** tyre wear and pace, overtaking difficulty, rival pace, and safety car
  length. These have not been fitted to race data. Read the percentages as a
  comparison between plans, not as odds.
- **Not included:** rain, penalties, crashes, retirements, virtual safety cars.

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

## Notice

This project is unofficial and is not associated in any way with the Formula 1
companies. F1, FORMULA ONE, FORMULA 1 and GRAND PRIX are trade marks of Formula One
Licensing B.V.

**Author:** Shambhavi Pillai
