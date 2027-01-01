from fit import *
A=pd.read_pickle(HERE+'/cache/laps.pkl').reset_index(drop=True)
def pitloss(A):
    A=A.sort_values(['race','drv','lap_number']); g=A.groupby(['race','drv'])
    rows=[]
    for (r,d),x in g:
        x=x.set_index('lap_number'); T=x.laptime; 
        for l in x.index[x.pit]:
            if l+1 not in x.index or l<4: continue
            near=[q for q in list(range(l-4,l))+list(range(l+2,l+6)) if q in x.index and x.status[q]=='G' and not x.pit[q] and not x.out[q]]
            if len(near)<4: continue
            rows.append((r,d,l,x.status[l],x.status.get(l+1),T[l]+T[l+1]-2*np.median(T[near])))
    return pd.DataFrame(rows,columns=['race','drv','lap','s0','s1','loss'])
def passes(A):
    # follower within 1 s at end of lap l-1; is it ahead at the end of lap l, no pit either car, green
    rows=[]
    for r,x in A.groupby('race'):
        P=x.pivot_table(index='lap_number',columns='drv',values='x'); pit=x.pivot_table(index='lap_number',columns='drv',values='pit',aggfunc='max').fillna(0)>0
        out=x.pivot_table(index='lap_number',columns='drv',values='out',aggfunc='max').fillna(0)>0; st=x.groupby('lap_number').status.first()
        n=k=0
        for l in P.index[2:]:
            if l-1 not in P.index or st[l]!='G' or st[l-1]!='G': continue
            o=P.loc[l-1].dropna().sort_values(); c=o.index
            for a,b in zip(c,c[1:]):
                if o[b]-o[a]<1 and not(pit.at[l,a] or pit.at[l,b] or out.at[l,a] or out.at[l,b]) and pd.notna(P.at[l,a]) and pd.notna(P.at[l,b]):
                    n+=1; k+=P.at[l,b]<P.at[l,a]
        rows.append((r,n,k,k/max(n,1)))
    return pd.DataFrame(rows,columns=['race','chances','passes','rate'])
if __name__=='__main__':
    p=pitloss(A); G=p[(p.s0=='G')&(p.s1=='G')]; 
    t=G.groupby('race').loss.agg(['median','count']).round(1).join(passes(A).set_index('race').round(3)); print(t.to_string())
    print('under SC', p[p.s0=='S'].groupby('race').loss.median().round(1).to_dict())
    m=G.groupby('race').loss.median(); q=p.assign(f=p.loss/p.race.map(m)); print('VSC factor',q[q.s0=='V'].f.median(),'n',(q.s0=='V').sum(), 'noise pit', (G.loss-G.race.map(m)).abs().median()*1.48)
    # SC / VSC frequency & retirements
    for s in 'SV':
        n=dur=races=0
        for r,x in A.groupby('race'):
            on=x.groupby('lap_number').status.apply(lambda v:(v==s).mean()>.3); st=(on&~on.shift(1,fill_value=False)).sum(); n+=st; dur+=on.sum(); races+=st>0
        print(s,'starts',n,'races with',races,'of 46 avg laps',dur/max(n,1))
    for y in (2025,2026):
        z=A[A.year==y].groupby(['race','drv']).agg(d=('dnf','first'),last=('lap_number','max')); print(y,'DNF rate',z.d.mean(),'in first 3 laps',(z.d&(z['last']<=3)).mean())
    print('stint p90',A[A.compound.isin(C)].groupby(['race','drv','stint','compound']).age.max().groupby('compound').quantile([.5,.9]).unstack())
    B=clean(A); b,o,s=fit(B); print('pooled',b.round(3),s)
