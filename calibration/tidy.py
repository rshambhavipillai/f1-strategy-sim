"""One row per car per lap, with crossing time, tyre, status."""
from load import *
import warnings; warnings.filterwarnings('ignore')
def windows(R,end):
    out=[]; cur=None
    if R.empty: return out
    for _,r in R.sort_values('date').iterrows():
        m=(r.message or '').upper(); t=r.date
        if 'VIRTUAL SAFETY CAR DEPLOYED' in m or m.startswith('VSC DEPLOYED'):
            if cur: out.append((*cur,t))
            cur=('V',t)
        elif 'SAFETY CAR DEPLOYED' in m:
            if cur: out.append((*cur,t))
            cur=('S',t)
        elif m.startswith('RED FLAG'):
            if cur: out.append((*cur,t))
            cur=('R',t)
        elif cur and cur[0]=='V' and ('ENDING' in m): out.append((*cur,t+pd.Timedelta(seconds=15))); cur=None
        elif cur and cur[0]=='S' and 'IN THIS LAP' in m: out.append((*cur,t+pd.Timedelta(seconds=60))); cur=None
        elif cur and cur[0]=='R' and ('RESUME' in m or 'RESTART' in m or 'GREEN' in m): out.append((*cur,t+pd.Timedelta(seconds=120))); cur=None
    if cur: out.append((*cur,end))
    return out
def build(s):
    k=s['key']; L,S,P,R,Z,Dr=[df(k,e) for e in ('laps','stints','pit','race_control','session_result','drivers')]
    L['t0']=pd.to_datetime(L.date_start,format='ISO8601',utc=True); L=L.sort_values(['driver_number','lap_number'])
    L['t1']=L.groupby('driver_number').t0.shift(-1); L['t1']=L.t1.fillna(L.t0+pd.to_timedelta(L.lap_duration,unit='s'))
    L=L.dropna(subset=['t1'])
    R['date']=pd.to_datetime(R.date,format='ISO8601',utc=True)
    W=windows(R,L.t1.max())
    L['status']='G'
    for a,x,y in W: L.loc[(L.t0<y)&(L.t1>x),'status']=a
    L['compound']=None; L['age']=np.nan; L['stint']=0
    for _,r in S.iterrows():
        m=(L.driver_number==r.driver_number)&L.lap_number.between(r.lap_start,r.lap_end)
        L.loc[m,'compound']=r.compound; L.loc[m,'age']=(r.tyre_age_at_start or 0)+L.lap_number[m]-r.lap_start; L.loc[m,'stint']=r.stint_number
    pits=set(zip(P.driver_number,P.lap_number)) if len(P) else set()
    L['pit']=[(d,l) in pits for d,l in zip(L.driver_number,L.lap_number)]
    L['out']=L.is_pit_out_lap.fillna(False).astype(bool)|L.groupby('driver_number').pit.shift(1).fillna(False).astype(bool)
    base=L.t1.min()
    L['x']=(L.t1-base).dt.total_seconds()
    L['pos']=L.groupby('lap_number').x.rank(method='first').astype(int)
    L=L.sort_values(['lap_number','x']); L['ahead']=L.groupby('lap_number').x.diff().fillna(99)
    L['gap']=L.x-L.groupby('lap_number').x.transform('min')
    L['laptime']=(L.t1-L.t0).dt.total_seconds()
    L['race']=f"{s['year']} {s['location']}"; L['year']=s['year']
    acr=dict(zip(Dr.driver_number,Dr.name_acronym)); L['drv']=L.driver_number.map(acr)
    L['team']=L.driver_number.map(dict(zip(Dr.driver_number,Dr.team_name)))
    fin=dict(zip(Z.driver_number,Z.position)); L['fin']=L.driver_number.map(fin); L['dnf']=L.driver_number.map(dict(zip(Z.driver_number,Z.dnf.astype(bool)|Z.dsq.astype(bool))))
    return L[['race','year','drv','team','lap_number','laptime','x','gap','ahead','pos','compound','age','stint','pit','out','status','fin','dnf']], W
A=[]; 
for i,s in enumerate(sorted(sessions(),key=lambda s:s['date_start'])):
    L,W=build(s); L['order']=i; A.append(L)
    n=int(L.lap_number.max()); last=L[L.lap_number==n]
    print(L.race.iloc[0],n,'status laps',{a:int(L[L.status==a].lap_number.nunique()) for a in 'SVR' if (L.status==a).any()},'pits',int(L.pit.sum()))
A=pd.concat(A); A.to_pickle(HERE+'/cache/laps.pkl')
f=A[A.lap_number==A.groupby('race').lap_number.transform('max')]
print('final-lap order vs official', (f.pos==f.fin).mean(), 'nan', A.isna().mean().round(4).to_dict())
