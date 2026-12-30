from load import *
import warnings; warnings.filterwarnings('ignore')
A=pd.read_pickle(HERE+'/cache/laps.pkl')
C=['SOFT','MEDIUM','HARD']
def clean(A,clear=1.5):
    A=A.reset_index(drop=True); A['ahead']=np.where(A.pos==1,99,A.ahead)
    prev=A.sort_values('lap_number').groupby(['race','drv']).status.shift(1).reindex(A.index).fillna('G')
    med=A[A.status=='G'].groupby('race').laptime.median(); m=A.race.map(med)
    wet=A[~A.compound.isin(C)].groupby('race').size(); n=A.groupby('race').size()
    ok=(A.status=='G')&(prev=='G')&(A.lap_number>2)&~A.pit&~A.out&A.compound.isin(C)&(A.ahead>clear)&(A.laptime<m*1.04)&(A.laptime>m*.95)
    B=A[ok].copy(); B=B[~B.race.isin([r for r in wet.index if wet[r]/n[r]>.08])]
    B['y']=B.laptime/m[B.index]*90   # scale to a 90 s lap
    return B
def fit(B,lam_w=300.,lam_p=30.,lam_f=100.,extra=None):
    """ridge: y = drv(race) + fuel*lap/len + pace_c + wear_c*age ; race deviations shrunk to the mean"""
    B=B.reset_index(drop=True); races=sorted(B.race.unique()); R={r:i for i,r in enumerate(races)}
    n=B.groupby('race').lap_number.transform('max'); fuel=(B.lap_number/n).values
    ri=B.race.map(R).values; ci=B.compound.map({c:i for i,c in enumerate(C)}).values
    age=B.age.values.astype(float); y=B.y.values.copy()
    nr=len(races); cols=[]
    p=1+2+3 + nr+ 3*nr+ nr   # fuel, pace M,H, wear SMH | fuel dev, pace dev, wear multiplier-like dev (common to compounds)
    X=np.zeros((len(B),p)); I=np.arange(len(B))
    X[:,0]=fuel; X[:,1]=ci==1; X[:,2]=ci==2; X[I,3+ci]=age
    o=6; X[I,o+ri]=fuel; o+=nr; X[I,o+3*ri+ci]=1; o+=3*nr; X[I,o+ri]=age*np.array([1.4,1.,.7])[ci]
    g=B.groupby(['race','drv']).ngroup().values   # within transform
    def dm(M):
        d=pd.DataFrame(M); return (d-d.groupby(g).transform('mean')).values
    Xd=dm(X); yd=dm(y[:,None])[:,0]
    pen=np.r_[np.full(6,1e-3),np.full(nr,lam_f),np.full(3*nr,lam_p),np.full(nr,lam_w*100)]
    w=np.ones(len(B))
    for _ in range(8):   # huber
        XtW=Xd.T*w; b=np.linalg.solve(XtW@Xd+np.diag(pen),XtW@yd); r=yd-Xd@b; s=1.48*np.median(abs(r)); w=1/np.maximum(1,abs(r)/(1.5*s))
    out=pd.DataFrame({'race':races,'fuel':b[0]+b[6:6+nr],'pM':b[1]+b[6+nr+1:6+4*nr:3]-b[6+nr:6+4*nr:3],'pH':b[2]+b[6+nr+2:6+4*nr:3]-b[6+nr:6+4*nr:3]})
    d=b[6+4*nr:]; 
    for i,c in enumerate('SMH'): out['w'+c]=b[3+i]+d*[1.4,1,.7][i]
    return b[:6],out,s
if __name__=='__main__':
    B=clean(A); print(len(B),B.race.nunique())
    for y in (2025,2026):
        b,o,s=fit(B[B.year==y]); print(y,'fuel %.2f pM %.2f pH %.2f wS %.3f wM %.3f wH %.3f'%tuple(b),'resid',round(s,2)); print(o.round(3).to_string())
    # stint length seen
    st=A[A.compound.isin(C)&(A.year==2026)].groupby(['race','drv','stint','compound']).age.max().reset_index()
    print(st.groupby('compound').age.describe(percentiles=[.5,.9]).round(1))
    # nonlinearity: residual by age bucket
