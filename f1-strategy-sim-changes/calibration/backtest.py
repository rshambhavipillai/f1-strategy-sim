"""Test the forecasts on the last 10 dry races of 2026, which nothing was fitted or tuned on."""
from forecast import *
from concurrent.futures import ProcessPoolExecutor
M=model(36)
te=[r for r in ORD.index[(ORD>=36)&(ORD<48)] if r not in WET]; fit_=[r for r in ORD.index[(ORD>=6)&(ORD<36)] if r not in WET]
def during(r): return evaluate([r],M,n=1000)
def pre(r): return pd.concat([before(r,M,[],1000),before(r,M,grid_of(r),1000)])
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        o=pd.concat(ex.map(during,te),ignore_index=True); a=pd.concat([o,*ex.map(during,fit_)],ignore_index=True); p=pd.concat(ex.map(pre,te),ignore_index=True)
    for n,d in (('test',o),('all',a),('pretest',p)): d.to_pickle(HERE+f'/cache/{n}.pkl')
    print(te,'excluded wet',[r for r in ORD.index[ORD>=36] if r in WET]); print(summ(o).to_string())
    for w,f in ((-1,'before qualifying'),(0,'with the grid known')):
        q=p[p.frac==w]; print(f,'places off',(q.med-q.act).abs().mean().round(2),'simple guess',(q.now-q.act).abs().mean().round(2),'in 80% range',q.in80.mean().round(2))
    for n,d in (('test',o),('all',a)):
        h=d[d.p1>.5]; print(n,d.race.nunique(),'races. Win chances above 50%: said',h.p1.mean().round(2),'won',(h.act==1).mean().round(2),'cases',len(h))
