from params import *
sys.path.insert(0, REPO+'/src')
import race_engine as E; from race_engine import Car,Plan,find_plans,simulate
from dataclasses import dataclass
@dataclass(frozen=True)
class T: name:str; laps:int; pit_loss_s:float; pace_s:tuple; wear_s:tuple; overtake_delta_s:float; lap_s:float=90
LOC={'Yas Island':'Yas Marina','Monte Carlo':'Monaco'}
A['loc']=A.race.str[5:].replace(LOC); ORD=A.groupby('race').order.first().sort_values(); LAPS=A.groupby('race').lap_number.max()
WET=[r for r,x in A.groupby('race') if (~x.compound.isin(C)).mean()>.08]
CB=clean(A)
def adjust(B,b):   # driver pace per lap, tyres and fuel removed
    n=B.race.map(LAPS); ci=B.compound.map({c:i for i,c in enumerate(C)}).astype(int)
    return B.y-b[0]*B.lap_number/n-np.r_[0,b[1],b[2]][ci]-np.r_[b[3],b[4],b[5]][ci]*B.age
def model(upto):
    """everything learned from races before `upto`"""
    B=CB[CB.order<upto]; b,o,s=fit(B); o['loc']=o.race.str[5:].replace(LOC)
    tr=o.groupby('loc')[['pM','pH','wS','wM','wH']].mean()
    p=PL[PL.race.map(ORD)<upto]; g=p[(p.s0=='G')&(p.s1=='G')&~p.race.isin(WET)]; g=g.assign(loc=g.race.str[5:].replace(LOC))
    c=g.groupby('loc').loss.agg(['median','count']); pl=c[c['count']>=8]['median']
    q=PS[PS.race.map(ORD)<upto].copy(); q['loc']=q.race.str[5:].replace(LOC); q=q.groupby('loc')[['chances','passes']].sum(); base=q.passes.sum()/q.chances.sum()
    rate=(q.passes+base*150)/(q.chances+150)
    return b,tr,pl,rate,base
def track(loc,laps,m,k,lap_s):
    b,tr,pl,rate,base=m; z=lap_s/90
    v=tr.loc[loc] if loc in tr.index else pd.Series(dict(pM=b[1],pH=b[2],wS=b[3],wM=b[4],wH=b[5]))
    return T(loc,laps,float(pl.get(loc,22.5)),(0,v.pM*z,v.pH*z),(v.wS*z,v.wM*z,v.wH*z),float(k*base/rate.get(loc,base)),lap_s)
def paces(upto):
    """prior driver pace: decayed average over earlier races, seconds per 90 s lap vs field"""
    return None
PL=pitloss(A); PS=passes(A)
