"""Tables 1 and 2: estimands of SAR and SDM by 2SLS for seven outcome models on the county map (n=3,103, p=1/2)."""
import json
from concurrent.futures import ProcessPoolExecutor
from models import *
def job(seed):
    S=Setup(counties(),7,True);t,a,b,c=simulated(S,'nonl',.5,600,seed);return {k:v for k,v in t.items()},a,b,c
if __name__=='__main__':
    S=Setup(counties(),7,True);res={};print('n',S.n,'pairs',int(S.A.nnz/2),'deg',S.deg.min(),S.deg.mean().round(2),S.deg.max())
    with ProcessPoolExecutor(10) as ex:L=list(ex.map(job,range(200,250)))
    for m in NAMES:
        if m=='nonl':
            t={k:np.mean([l[0][k] for l in L],0) for k in L[0][0]};mc={k:(np.std([l[0][k] for l in L],0)/len(L)**.5).tolist() for k in t};ade,ate,ane=[np.mean([l[i] for l in L]) for i in(1,2,3)]
            print('nonl mcse',mc,[np.std([l[i] for l in L])/len(L)**.5 for i in(1,2,3)])
        else:t,ade,ate,ane=exact(S,m);mc=None
        res[m]=dict(ade=ade,ate=ate,ane=ane,mcse=mc,spec={k:dict(th=list(map(float,v)),lp=list(map(float,lesage(S,v)))) for k,v in t.items()})
        print(m,'ADE %.3f ATE %.3f ANE %.3f'%(ade,ate,ane))
        for k,q in res[m]['spec'].items():print('   ',k,np.round(q['th'],3),'LP',np.round(q['lp'],3))
    # unequal beta_i: weighted average representation and the two instruments
    T=Tmat(S,'het');WT=S.W@T;info=dict(mean=float(S.bi.mean()),share_high=float((S.bi>.5).mean()))
    for k,H in(('share',S.W),('number',S.A)):
        w=np.asarray(H.multiply(WT).sum(1)).ravel();info[k]=dict(rho=float(w@S.bi/w.sum()),wmin=float(w.min()/w.mean()),wmax=float(w.max()/w.mean()),corr_deg=float(np.corrcoef(w,S.deg)[0,1]))
    res['het_info']=info;print(info);json.dump(res,open(ROOT/'results/mc1_estimands.json','w'),indent=1)
