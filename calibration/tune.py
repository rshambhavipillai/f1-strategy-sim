from forecast import *
from concurrent.futures import ProcessPoolExecutor
import random,time
tr=[r for r in ORD.index[(ORD>=6)&(ORD<36)] if r not in WET][::2]; M=model(36)
def go(h):
    HP.update(h); return h,summ(evaluate(tr,M,n=100))
if __name__=='__main__':
    random.seed(0); hs=[dict(**HP)]
    for _ in range(int(sys.argv[1])): hs.append(dict(alpha=random.choice([.3,.5,.7,.9]),beta=random.choice([0,.02,.035,.05]),n0=random.choice([5.,12.,25.]),k=random.choice([.5,.8,1.2,1.8,2.5]),rp=random.choice([.08,.15,.22,.3]),ln=random.choice([.25,.35,.5]),follow=random.choice([.6,.9]),gain=random.choice([3.,0.,-3.,-6.,-9.]),wm=random.choice([1.,1.15]),vsc=random.choice([.5,.65])))
    t=time.time(); 
    with ProcessPoolExecutor(int(sys.argv[2])) as ex: R=list(ex.map(go,hs))
    print(time.time()-t); R.sort(key=lambda x:x[1].loc['all','crps'])
    for h,s in R[:8]+[r for r in R if r[0]==hs[0]]: print(h,s.crps.tolist(),'m',s.m.tolist(),'h',s.h.iloc[-1],'80:',s.in80.iloc[-1],'b3',s.b3.iloc[-1],s.h3.iloc[-1])
    D=pd.DataFrame([dict(h,c=s.loc['all','crps']) for h,s in R]); 
    for c in D.columns[:-1]: print(c,D.groupby(c).c.mean().round(3).to_dict())
