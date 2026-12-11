"""Exact quantities on the contiguity network: negative weights in the SDM, departures Delta_M, and total effects whose
part within path distance K comes from the design (n^-1 [M_K,T]) and whose remainder comes from the SAR model;
the bound for the direct effect in Proposition 3; and the norms of the overlap kernels on the three networks."""
import json
from models import *
S=Setup(counties(),7,True);n=S.n;I=sp.identity(n,format='csr');A,W=S.A,S.W;Wd=W.toarray();res={}
MK=[I]+[ball(A,s) for s in(1,2,3)]
HS=partial([I,W],S.W20)
fr=lambda a:(float((a*a).sum())/n)**.5
def xi(r):
    """n^(-1/2) times the Frobenius norms of the diagonal and off-diagonal parts of the residual of S(r)' on span{I,W}."""
    X=np.linalg.inv(np.eye(n)-r*Wd).T;X=X-np.trace(X)/n*np.eye(n)-float((X*Wd).sum()/(Wd*Wd).sum())*Wd;d=np.diag(np.diag(X));return fr(d),fr(X-d)
for m in NAMES:
    if m=='nonl':continue
    T=Tmat(S,m);WT=W@T;r=float(W.multiply(T).sum()/W.multiply(WT).sum());b=np.trace(T-r*WT)/n;Ts=b*np.linalg.inv(np.eye(n)-r*Wd);d=T-Ts;R=T-r*WT-b*np.eye(n);Rd=np.diag(np.diag(R));x=xi(r);rd,ro=fr(Rd),fr(R-Rd)
    e=dict(rho=r,ate=T.sum()/n,ati=Ts.sum()/n,ade=np.trace(T)/n,adi=np.trace(Ts)/n,delta_nb=float((I+A).multiply(d).sum())/n,total_K=[Ts.sum()/n+float(M.multiply(d).sum())/n for M in MK],diff_direct=(np.trace(Ts)-np.trace(T))/n,bound_direct=x[0]*rd+x[1]*ro,r_d=rd,r_o=ro,xi=x)
    if m!='none':
        w=np.asarray(HS.multiply(WT).sum(1)).ravel();w=w*np.sign(w.sum());e['sdm_neg_share']=float((w<0).mean());e['sdm_neg_mass']=float(-w[w<0].sum()/w[w>0].sum())
    res[m]=e;print(m,{k:(np.round(x,4).tolist() if x is not None else None) for k,x in e.items()},flush=True)
res['xi_half']=xi(.5);res['kernel']={}
for g,G in(('rgg400',rgg(400,6,np.random.default_rng(5))),('rgg1600',rgg(1600,6,np.random.default_rng(5))),('county',A)):
    out=[]
    for s in(1,2,3):k=np.asarray(abs(kernel(G,s)).sum(1)).ravel();out.append(dict(s=s,rms=float((k**2).mean()**.5),max=float(k.max()),maxN=int(ball(G,s).sum(1).max())))
    res['kernel'][g]=dict(n=G.shape[0],norms=out);print(g,res['kernel'][g])
print('xi(0.5)',res['xi_half'])
json.dump(res,open(ROOT/'results/exact_effects.json','w'),indent=1,default=float)
