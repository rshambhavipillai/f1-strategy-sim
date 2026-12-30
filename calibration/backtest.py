from forecast import *
te=[r for r in ORD.index[ORD>=36] if r not in WET]; print(te,'excluded wet',[r for r in ORD.index[ORD>=36] if r in WET])
o=evaluate(te,model(36),n=1000); o.to_pickle(HERE+'/cache/test.pkl'); print(summ(o).to_string())
hcr=(o.now-o.act).abs(); print('hold MAE vs CRPS', hcr.mean(), o.crps.mean())
print('per race',o.assign(m=(o.med-o.act).abs(),h=(o.now-o.act).abs()).groupby('race')[['m','h']].mean().round(2).to_string())
print('non-dnf only',summ(o[~o.dnf.astype(bool)]).loc['all'].to_dict())
for c,t in (('p1',1),('p3',3),('p10',10)):
    q=pd.cut(o[c],[-.01,.05,.25,.5,.75,.95,1.01]); print(c,pd.DataFrame(dict(pred=o.groupby(q)[c].mean(),real=(o.act<=t).groupby(q).mean(),n=o.groupby(q).size())).round(2).to_string())
w=o.loc[o.groupby(['race','frac']).p1.idxmax()]; print('winner picked',(w.act==1).groupby(w.frac).mean().to_dict(),'leader won',(o[o.now==1].act==1).groupby(o[o.now==1].frac).mean().to_dict())
