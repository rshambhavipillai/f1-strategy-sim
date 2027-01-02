"""Write race_data/season.json: the races of the season and every driver's usual pace.

Change LINEUP when a seat changes. Needs tidy.py and export.py to have been run."""
from forecast import *
from names import NAMES,slug
from fetch import get
YEAR=2027
# As announced on 2026-11-26, https://grandepremio.com/en/f1/f1-2027-grid-complete-all-22-drivers-and-11-teams-confirmed-after-haas-bearman-deal/
LINEUP='ANT RUS LEC HAM VER HAD NOR PIA LAW LIN GAS COL BEA CAM HUL BOR SAI ALB ALO STR PER BOT'.split()
# Circuits with no race since 2025: laps and a rough dry race lap, in seconds. The rest is an average of the other circuits.
NEW={'Portimão':(66,81.),'Istanbul':(58,90.)}
b=model(99)[0]; ORD['next']=int(ORD.max())+1; pr=prior('next',b); last=A.sort_values('order').groupby('drv').team.last(); years=sorted({r[:4] for r in ORD.index[(ORD>=ORD['next']-8)&(ORD<ORD['next'])]})
missing=[d for d in LINEUP if d not in pr]; print('no recent pace, so given the slower quarter mark:',missing)
mid=pr.median(); races=[]
for s in sorted(get(f'sessions{YEAR}',f'sessions?year={YEAR}&session_name=Race'),key=lambda s:s['date_start']):
    if s.get('is_cancelled'): continue
    loc=LOC.get(s['location'],s['location']); d=dict(slug=slug(f"{YEAR} {s['location']}"),title=f'{NAMES[loc]} {YEAR}',date=s['date_start'][:10],meeting=s['meeting_key'])
    if loc in NEW and not (A['loc']==loc).any(): d.update(laps=NEW[loc][0],lap_s=NEW[loc][1])
    races.append(dict(d,track=NAMES[loc]))
out=dict(basis='the last dry races of '+' and '.join(years),before=PRE,races=races,drivers=[dict(name=d,team=last[d],pace=round(float(pr.get(d,pr.quantile(.75))-mid),3)) for d in LINEUP])
pathlib.Path(REPO,'race_data/season.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print(len(races),'races'); print(sorted([(d['pace'],d['name'],d['team']) for d in out['drivers']]))
