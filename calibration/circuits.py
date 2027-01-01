"""Write what the replays need: race_data/circuits.json and race_data/replays/*.json.

Outline: where one car was during one clean lap, resampled to equal time steps, so a
dot moving along it slows down in the corners as the real car did.
Replays: when every car really crossed the line. Needs tidy.py to have been run."""
from fetch import get
from load import *
from names import NAMES
N=240; OUT=pathlib.Path(REPO)/'race_data'; (OUT/'replays').mkdir(exist_ok=True)
A=pd.read_pickle(HERE+'/cache/laps.pkl')
def outline(s):
    k=s['key']; L=df(k,'laps').dropna(subset=['lap_duration','date_start'])
    L=L[(L.lap_number>3)&~L.is_pit_out_lap.fillna(False).astype(bool)].sort_values('lap_duration')
    for _,l in L.iloc[[0,5,10,20]].iterrows():
        t0=pd.to_datetime(l.date_start,utc=True); t1=t0+pd.Timedelta(seconds=l.lap_duration); pad=pd.Timedelta(seconds=1)
        f=lambda t:t.strftime('%Y-%m-%dT%H:%M:%S.%f')
        d=pd.DataFrame(get(f'{k}_outline_{l.driver_number}_{l.lap_number}',f'location?session_key={k}&driver_number={l.driver_number}&date>{f(t0-pad)}&date<{f(t1+pad)}'))
        if len(d)<150: continue
        t=(pd.to_datetime(d.date,format='ISO8601',utc=True)-t0).dt.total_seconds().values
        if np.diff(t).max()>2: continue
        q=np.arange(N)/N*l.lap_duration; x,y=np.interp(q,t,d.x),np.interp(q,t,d.y)
        # the last point and the first must be one step apart, like the rest
        if np.hypot(x[-1]-x[0],y[-1]-y[0])>3*np.hypot(np.diff(x),np.diff(y)).max(): continue
        m=max(np.ptp(x),np.ptp(y))/1000
        return [[round(a),round(b)] for a,b in zip((x-x.min())/m,(y-y.min())/m)]
if __name__=='__main__':
    S={s['location']:s for s in sorted(sessions(),key=lambda s:s['date_start'])}   # latest race at each circuit
    C=json.loads((OUT/'circuits.json').read_text()) if (OUT/'circuits.json').exists() else {}   # keep the old outline if a new one fails
    files={}   # written together at the end, so a failed run changes nothing
    for loc,s in S.items():
        name=NAMES[{'Monte Carlo':'Monaco','Yas Island':'Yas Marina'}.get(loc,loc)]; o=outline(s)
        if o: C[name]=o
        print(name,bool(o))
    files[OUT/'circuits.json']=(json.dumps(C,separators=(',',':'),ensure_ascii=False))
    slug=lambda r:'2026-'+r[5:].lower().replace(' ','-').replace('é','e').replace('ã','a')
    for r in json.loads((OUT/'index.json').read_text()):
        x=A[A.race.map(lambda v:v[:4]=='2026' and slug(v)==r)]; X={}
        for d,y in x.groupby('drv'):
            y=y.set_index('lap_number').x; X[d]=[round(float(y[l]),1) if l in y.index else None for l in range(1,int(y.index.max())+1)]
        # a lap counts as slow when most of the cars on it were under the safety car
        s=x.groupby('lap_number').status.agg(lambda v:v.mode()[0])
        slow={int(l):{'S':'sc','V':'vsc','R':'sc'}[v] for l,v in s.items() if v!='G'}
        files[OUT/'replays'/f'{r}.json']=(json.dumps(dict(x=X,slow=slow),separators=(',',':')))
        print(r,len(X),slow)
    for f,text in files.items():
        part=f.with_suffix('.part'); part.write_text(text); part.replace(f)
