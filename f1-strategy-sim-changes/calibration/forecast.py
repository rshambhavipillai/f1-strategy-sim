from backtest_model import *
import time as _t
ADJ={}
def race_pace(r,b,lapmax=999):
    x=CB[(CB.race==r)&(CB.lap_number<=lapmax)]; 
    if x.empty: return pd.Series(dtype=float),pd.Series(dtype=int)
    a=adjust(x,b); g=a.groupby(x.drv); return g.median(),g.size()
def prior(r,b,dec=.75,cache={}):
    o=ORD[r]; num={};den={}
    for q in ORD.index[(ORD<o)&(ORD>=o-8)]:
        if q in WET: continue
        if q not in cache:
            m,n=race_pace(q,b); m=m[n>=5]; cache[q]=m-m.median()
        w=dec**(o-ORD[q])
        for d,v in cache[q].items(): num[d]=num.get(d,0)+w*v; den[d]=den.get(d,0)+w
    return pd.Series({d:num[d]/(den[d]+.3)+.0 for d in num})
HP=dict(alpha=.3,beta=.035,n0=12.,k=2.5,rp=.15,ln=.35,follow=.6,wm=1.,gain=-6.,sc=.5,vsc=.5)
def state(r,L,b,pit_loss):
    n0=HP['n0']
    x=A[A.race==r]; cur=x[x.lap_number==L].sort_values('x'); 
    st=x[x.lap_number<=L].groupby('drv').compound.nunique()
    pr=prior(r,b); m,n=race_pace(r,b,L); lap_s=x[x.status=='G'].laptime.median()
    med=(m-pr.reindex(m.index).fillna(0)).median() if len(m) else 0
    nxt=x[x.lap_number==L+1].set_index('drv').compound
    cars=[]
    for j,(_,c) in enumerate(cur.iterrows()):
        p=HP['alpha']*pr.get(c.drv,pr.quantile(.75) if len(pr) else 0)+HP['beta']*(j-len(cur)/2); k=n.get(c.drv,0)
        if k: p=(p*n0+(m[c.drv]-med)*k)/(n0+k)
        gap,tyre,age,two=float(c.gap),c.compound,int(c.age)+1,bool(st[c.drv]>1)
        if c.pit and c.drv in nxt:   # in the pit lane: new tyres are on, most of the time loss is still to come
            two=two or nxt[c.drv]!=tyre; gap,tyre,age=gap+.8*pit_loss,nxt[c.drv],0
        cars.append(Car(c.drv,gap,tyre.lower(),age,float(p*lap_s/90),two))
    cars.sort(key=lambda c:c.gap_s); lead=cars[0].gap_s
    for c in cars: c.gap_s-=lead
    f=x.groupby('drv').agg(fin=('fin','first'),last=('lap_number','max'),d=('dnf','first')); f['key']=f.fin.fillna(100-f['last']); rank=f.key.rank(method='first')
    lost=x.groupby('drv').lap_number.max(); 
    act=rank[[c.name for c in cars]].rank().astype(int).values; dn=f.d[[c.name for c in cars]].values
    return cars,act,dn,lap_s
def predict(cars,t,L,laps,n=300,seed=1):
    pl=[]; ca={}
    for c in cars:
        key=(c.compound,c.tyre_age,c.used_two_compounds)
        if key not in ca:
            o=find_plans(c,t,L+1,laps,2); ca[key]=o[0][0] if o else Plan()
        pl.append(ca[key])
    return simulate(cars,pl,t,L+1,laps,n,HP['sc'],seed,[4]*len(cars)),pl
def evaluate(races,m,n=300,fr=(0,.25,.5,.75)):
    out=[]; x=A; k=HP['k']; E.CHEAP_STOP_GAIN_S=HP['gain']; E.VSC_CHANCE=HP['vsc']; E.RACE_PACE_NOISE_S=HP['rp']; E.LAP_NOISE_S=HP['ln']; E.FOLLOW_GAP_S=HP['follow']
    for r in races:
        laps=int(LAPS[r]); loc=r[5:]; loc=LOC.get(loc,loc)
        for f in fr:
            L=max(1,int(laps*f)); cars,act,dn,ls=state(r,L,m[0],float(m[2].get(loc,22.5)))
            if any(c.compound.upper() not in C for c in cars) or len(cars)<10: continue
            t=track(loc,laps,m,k,ls,HP['wm']); sim,pl=predict(cars,t,L,laps,n); pos=sim['position']; done=x[(x.race==r)&x.pit&(x.lap_number>L)].groupby('drv').size()
            e=pos.mean(0); now=np.arange(1,len(cars)+1); er=pd.Series(e).rank().values
            for i in range(len(cars)):
                p3=(pos[:,i]<=3).mean(); lo,hi=np.percentile(pos[:,i],[10,90]); lo5,hi5=np.percentile(pos[:,i],[25,75])
                out.append(dict(race=r,frac=f,drv=cars[i].name,act=act[i],now=now[i],mean=e[i],med=np.median(pos[:,i]),rank=er[i],p1=(pos[:,i]==1).mean(),p3=p3,p10=(pos[:,i]<=10).mean(),in80=lo<=act[i]<=hi,in50=lo5<=act[i]<=hi5,dnf=dn[i],stops=sim['stops'][:,i].mean(),real=done.get(cars[i].name,0),
                  crps=np.abs(pos[:,i]-act[i]).mean()-.5*np.abs(pos[:,i][:,None]-pos[:,i][None]).mean()))
    return pd.DataFrame(out)
def summ(o):
    g=o.assign(m=(o.med-o.act).abs(),h=(o.now-o.act).abs(),b3=(o.p3-(o.act<=3))**2,h3=((o.now<=3)*1.-(o.act<=3))**2).groupby('frac')
    d=g[['m','h','crps','in50','in80','b3','h3','stops','real']].mean(); d['ll']=pd.Series(-np.log(np.where(o.act==1,o.p1,1-o.p1).clip(.003,1))).groupby(o.frac.values).mean()*20; d.loc['all']=d.mean(); return d.round(3)
# Before the start: a driver's pace is a*usual pace+b*grid place, and the first corners move each car about `spread` places.
PRE=dict(grid=dict(a=.3,b=.035,spread=1.),none=dict(a=.5,b=0.,spread=6.))
KEY={f"{s['year']} {s['location']}":s['key'] for s in sessions()}
def grid_of(r):
    """The order after qualifying, or nothing."""
    f=D/f'{KEY[r]}_grid.json'; g=J(f'{KEY[r]}_grid') if f.exists() else []; n={d['driver_number']:d['name_acronym'] for d in J(f'{KEY[r]}_drivers')}
    return [n[x['driver_number']] for x in sorted((x for x in g if x.get('position')),key=lambda x:x['position']) if x['driver_number'] in n]
def before(r,m,grid,n=300,seed=1):
    E.CHEAP_STOP_GAIN_S=HP['gain']; E.VSC_CHANCE=HP['vsc']
    x=A[A.race==r]; laps=int(LAPS[r]); loc=LOC.get(r[5:],r[5:]); pr=prior(r,m[0]); q=PRE['grid' if grid else 'none']
    lap_s=A[(A['loc']==loc)&(A.status=='G')&(A.order<ORD[r])].laptime.median(); lap_s=90 if pd.isna(lap_s) else lap_s
    f=x.groupby('drv').agg(fin=('fin','first'),last=('lap_number','max')); f['key']=f.fin.fillna(100-f['last'])
    usual={d:pr.get(d,pr.quantile(.75)) for d in f.index}
    order=[d for d in grid if d in f.index] if grid else []; order+=sorted([d for d in f.index if d not in order],key=usual.get)
    t=track(loc,laps,m,HP['k'],lap_s,HP['wm']); start=min(C,key=lambda c:min(z for _,z in find_plans(Car('',0,c.lower(),0),t,1,laps,2))).lower()
    cars=[Car(d,0.,start,0,float((q['a']*usual[d]+q['b']*(i-len(order)/2))*lap_s/90)) for i,d in enumerate(order)]
    pl=[find_plans(cars[0],t,1,laps,2)[0][0]]*len(cars)
    pos=simulate(cars,pl,t,1,laps,n,HP['sc'],seed,[4]*len(cars),start_spread=[q['spread']]*len(cars))['position']
    act=f.key.rank(method='first')[order].astype(int).values
    return pd.DataFrame([dict(race=r,frac=0 if grid else -1,drv=d,act=act[i],now=i+1,med=np.median(pos[:,i]),p1=(pos[:,i]==1).mean(),p3=(pos[:,i]<=3).mean(),p10=(pos[:,i]<=10).mean(),
        in80=np.percentile(pos[:,i],10)<=act[i]<=np.percentile(pos[:,i],90),in50=0,stops=0,real=0,crps=np.abs(pos[:,i]-act[i]).mean()-.5*np.abs(pos[:,i][:,None]-pos[:,i][None]).mean()) for i,d in enumerate(order)])
if __name__=='__main__':
    s=_t.time(); tr=[r for r in ORD.index[(ORD>=6)&(ORD<36)] if r not in WET]; m=model(36)
    print(len(tr),'track rates',m[3].round(3).to_dict(),m[4],m[0].round(3)); 
    o=evaluate(tr,m,n=150); print(summ(o).to_string(),_t.time()-s)
    x=A[(A.order<36)&(A.order>=6)&~A.race.isin(WET)]; print('real stops/car',x.groupby(['race','drv']).pit.sum().mean(),'engine from lap1',o[o.frac==0].stops.mean())
