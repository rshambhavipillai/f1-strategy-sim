import json,pathlib,sys
HERE=str(pathlib.Path(__file__).parent); REPO=str(pathlib.Path(HERE).parent)
import pandas as pd, numpy as np
D=pathlib.Path(HERE)/'cache'
J=lambda n: json.loads((D/f'{n}.json').read_text())
def sessions(): return [dict(s,key=s['session_key']) for y in (2025,2026,2027) if (D/f'sessions{y}.json').exists() for s in J(f'sessions{y}')
    if not s.get('is_cancelled') and (D/f"{s['session_key']}_laps.json").exists()]   # cancelled or not run yet
def df(k,e): return pd.DataFrame(J(f'{k}_{e}'))
