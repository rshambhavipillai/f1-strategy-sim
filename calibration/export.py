"""Refit on every race and write src/tracks.py and race_data/*.json."""
from forecast import *
import json, pathlib
ROOT=pathlib.Path(REPO); OUT=ROOT/'race_data'
NAMES={'Yas Marina':'Abu Dhabi','Melbourne':'Australia','Spielberg':'Austria','Baku':'Azerbaijan','Sakhir':'Bahrain','Spa-Francorchamps':'Belgium','São Paulo':'Brazil','Montréal':'Canada','Shanghai':'China','Imola':'Emilia Romagna','Silverstone':'Great Britain','Budapest':'Hungary','Monza':'Italy (Monza)','Suzuka':'Japan','Las Vegas':'Las Vegas','Kuala Lumpur':'Malaysia','Mexico City':'Mexico','Miami Gardens':'Miami','Monaco':'Monaco','Zandvoort':'Netherlands','Lusail':'Qatar','Jeddah':'Saudi Arabia','Marina Bay':'Singapore','Barcelona':'Spain (Barcelona)','Madrid':'Spain (Madrid)','Austin':'United States'}
FALLBACK={'Melbourne':19.3}   # source in the header
M=model(99); g=A[A.status=='G'].groupby('race').laptime.median()
full=A.groupby('race').agg(loc=('loc','first'),laps=('lap_number','max'),o=('order','first')).sort_values('o')
rows=[]
for loc,name in sorted(NAMES.items(),key=lambda x:x[1]):
    last=full[full['loc']==loc].iloc[-1]; laps={'Melbourne':58}.get(loc,int(full[full['loc']==loc].laps.max()))
    t=track(loc,laps,M,HP['k'],float(g[last.name])); pl=t.pit_loss_s if loc in M[2].index and loc not in FALLBACK else FALLBACK.get(loc,22.5)
    rows.append(f'    Track("{name}", {laps}, {pl:.1f}, {t.lap_s:.1f}, ({", ".join("%.2f"%v for v in t.pace_s)}), ({", ".join("%.3f"%v for v in t.wear_s)}), {t.overtake_delta_s:.1f}),')
    if loc not in M[2].index: print('fallback pit',loc)
(ROOT/'src/tracks.py').write_text('''"""
Circuit data for the race engine. Written by calibration/export.py.

Fitted to every dry race of 2025 and 2026, from OpenF1 (https://openf1.org),
CC BY-NC-SA 4.0. Non-commercial use only.

pit_loss_s        median time lost by a green-flag stop. Australia had
                  too few clean ones, so its is a formula1.com figure compiled in
                  https://github.com/diogovasconcelos99/parc-ferme/pull/102
lap_s             median green-flag race lap
pace_s, wear_s    soft, medium, hard: seconds against a fresh soft, and seconds
                  lost per lap of tyre age
overtake_delta_s  pace advantage, in seconds per lap, needed to pass easily.
                  Scaled from how often cars within a second got past.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Track:
    name: str
    laps: int
    pit_loss_s: float
    lap_s: float
    pace_s: Tuple[float, float, float]
    wear_s: Tuple[float, float, float]
    overtake_delta_s: float


_TRACKS = [
'''+'\n'.join(rows)+'''
]

TRACKS = {t.name: t for t in _TRACKS}
''')
print('\n'.join(rows))
index=[]
for r in full.index[full.o>=24]:
    if r in WET: continue
    x=A[A.race==r]; n=int(LAPS[r]); loc=full['loc'][r]; laps={}
    f=x.groupby('drv').agg(team=('team','first'),fin=('fin','first'),last=('lap_number','max'))
    for L in range(1,n-1):
        cars,_,_,_=state(r,L,M[0],float(M[2].get(loc,22.5)))
        if any(c.compound.upper() not in C for c in cars): continue
        laps[L]=[[c.name,round(c.gap_s,1),c.compound,c.tyre_age,round(c.pace_s,2),int(c.used_two_compounds)] for c in cars]
    stops={}
    for d,y in x.sort_values('lap_number').groupby('drv'):
        y=y.set_index('lap_number'); stops[d]=[[int(l),y.compound[l+1].lower()] for l in y.index[y.pit] if l+1 in y.index]
    slug=r[5:].lower().replace(' ','-').replace('é','e').replace('ã','a'); slug=f'2026-{slug}'
    d=dict(title=f"{NAMES[loc]} 2026",track=NAMES[loc],laps=n,drivers={k:dict(team=v.team,finish=None if pd.isna(v.fin) else int(v.fin)) for k,v in f.iterrows()},stops=stops,states=laps)
    (OUT/f'{slug}.json').write_text(json.dumps(d,separators=(',',':'),ensure_ascii=False)); index.append(slug)
(OUT/'index.json').write_text(json.dumps(index))
o=pd.read_pickle(HERE+'/cache/test.pkl'); s=summ(o)
nm={0:'Lap 1',.25:'A quarter in',.5:'Halfway',.75:'Three quarters in'}
(OUT/'accuracy.json').write_text(json.dumps(dict(races=[f"{NAMES[LOC.get(q[5:],q[5:])]} 2026" for q in o.race.unique()],
  rows=[dict(when=nm[f],simulator=round(float(s.m[f]),2),hold=round(float(s.h[f]),2),range80=round(float(s.in80[f]),2)) for f in nm]),indent=1,ensure_ascii=False))
