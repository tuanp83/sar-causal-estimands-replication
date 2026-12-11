"""Numerical checks of the results on higher-order models, model-assisted effects, explicit bounds, weak treatments
and exact randomization tests. Output: results/check_theory3.txt"""
import numpy as np, itertools
from sarlib import *
rng=np.random.default_rng(8);out=[]
def P(*a):s=' '.join(str(x) for x in a);print(s);out.append(s)
br=lambda A,B:float((A*B).sum())
off=lambda B:B-np.diag(np.diag(B))
def est(T,W,q):
    """Model of order q: regressors I,W,..,Wo_{q-1}, excluded instrument Wo_q; equal probabilities."""
    n=len(W);Cs=[np.eye(n)]+[off(np.linalg.matrix_power(W,r)) for r in range(1,q)];H=Cs+[off(np.linalg.matrix_power(W,q))]
    G=np.array([[br(a,W@T)]+[br(a,c) for c in Cs] for a in H]);th=np.linalg.solve(G,[br(a,T) for a in H]);return th,np.linalg.solve(np.eye(n)-th[0]*W,sum(t*c for t,c in zip(th[1:],Cs)))
def srg_petersen():
    v=list(itertools.combinations(range(5),2));return np.array([[float(not set(a)&set(b)) for b in v] for a in v])
cyc=lambda m:np.roll(np.eye(m),1,1);ring=lambda m:(cyc(m)+cyc(m).T)/2
blk=lambda B,c:np.kron(np.eye(c),B)
NET=[('Petersen graph (3 eigenvalues)',srg_petersen()/3,2),('two Petersen graphs',blk(srg_petersen()/3,2),2),('directed 3-cycle',cyc(3),2),('directed 4-cycle',cyc(4),3),('ring of 5 (3 eigenvalues)',ring(5),2),('ring of 7 (4 eigenvalues)',ring(7),3),('ring of 7, too small order',ring(7),2),('two groups of 4',blk((np.ones((4,4))-np.eye(4))/3,2),1),('groups 3 and 5',np.block([[ (np.ones((3,3))-np.eye(3))/2,np.zeros((3,5))],[np.zeros((5,3)),(np.ones((5,5))-np.eye(5))/4]]),1)]
for nm,W,q in NET:
    n=len(W);d=[];t=[]
    for _ in range(5):
        T=np.eye(n)+.3*rng.normal(size=(n,n));_,Ts=est(T,W,q);d.append(abs(np.trace(T-Ts))/n);t.append(abs((T-Ts).sum())/n)
    P('Theorem 3:',nm,'q',q,'max|ADE-ADI| %.1e'%max(d),'max|ATE-ATI| %.1e'%max(t))
# explicit bounds
A=rgg(150,6,rng).toarray();W=rownorm(A).toarray();n=len(W);I=np.eye(n);k=A.sum(1)
for nm,T in(('neighbours',I+.5*W),('unequal g',np.linalg.solve(I-.4*W,np.diag(k/k.mean()))),('random',np.diag(rng.uniform(.5,1.5,n))+.3*A*rng.random((n,n))*W)):
    th,Ts=est(T,W,1);r=th[0];R=T-r*W@T-th[1]*I;w=W.max();S=np.linalg.inv(I-r*W);m=S.sum(0)
    lhs=abs(np.trace(T-Ts))/n;rhs=abs(r)*w/(1-abs(r))*(abs(off(R)).sum()/n+abs(r)*abs(np.diag(R)).sum()/n)
    P('Prop bounds',nm,'direct %.5f <= %.5f'%(lhs,rhs),' total %.5f = %.5f <= %.5f'%((T-Ts).sum()/n,m@R.sum(1)/n,abs(m).max()*abs(R.sum(1)).sum()/n))
# constants in the expansion: |ADI-ADE|, |ATI-ATE| <= 57 C^3/c^2 eps^2
w=W.sum(0);g=rng.uniform(.5,1.5,n);g=g+(n-(0))*0;g=g-(w-1)*((w-1)@g)/((w-1)@(w-1))
Gm=A*rng.uniform(0,1,(n,n))*W;G2=rng.normal(size=(n,n))/n;C=max(abs(g).max(),abs(Gm).sum(0).max(),abs(Gm).sum(1).max(),abs(G2).sum(0).max(),abs(G2).sum(1).max(),1)
cH=br(A,W@np.diag(g))/n
def estH(T,H):
    r=br(H,T)/br(H,W@T);b=np.trace(T-r*W@T)/n;return r,b,b*np.linalg.inv(I-r*W)
for e in(.1,.05,.02):
    T=np.diag(g)+e*Gm+e*e*G2;r,b,Ts=estH(T,A);P('Prop expansion eps',e,'admissible',e<=min(1,cH/(8*C)),'direct %.2e <= %.2e total %.2e <= %.2e'%(abs(np.trace(T-Ts))/n,47*C**3/cH**2*e*e,abs((T-Ts).sum())/n,57*C**3/cH**2*e*e))
# model-assisted estimator: expectation equals [M,T]/n for every theta; enumeration on 9 units, nonlinear outcomes
m=9;A9=(rgg(m,3,rng).toarray()>0)*1.;W9=A9/A9.sum(1,keepdims=True);p=rng.uniform(.3,.7,m);v=p*(1-p);DD=np.array(list(itertools.product([0,1],repeat=m)));pw=np.prod(np.where(DD==1,p,1-p),1);a=rng.normal(size=m)
YY=a+DD+1.*(DD@W9.T>=.5)+.5*DD*(DD@W9.T);Dt=DD-p;T9=(YY*pw[:,None]).T@Dt/v;M=np.eye(m)+A9
for r,b in((0,0),(.4,1.),(-.7,2.)):
    Tm=b*np.linalg.inv(np.eye(m)-r*W9);u=YY-Dt@Tm.T;P('Model-assisted, theta',(r,b),'expectation',br(M,Tm)/m+pw@((Dt/v@M.T)*u).sum(1)/m,'target',br(M,T9)/m)
# variance comparison at p=1/2 under the SAR model
m=9;Dt=DD-.5;pw=np.full(len(DD),1/len(DD));Ts=np.linalg.inv(np.eye(m)-.5*W9);f=rng.normal(size=m);Y=f+Dt@Ts.T;Var=lambda z:pw@z**2-(pw@z)**2
z0=((Dt/.25@M.T)*Y).sum(1);z1=((Dt/.25@M.T)*f).sum(1);zq=((Dt/.25@M.T)*(Dt@Ts.T)).sum(1);P('Variance, design-based minus assisted',Var(z0)-Var(z1),'quadratic form',Var(zq))
# targeted coefficients on the contiguity network: implied effect equals the causal one
Ac=counties();Wc=rownorm(Ac);sp_=Spectrum(Ac);nc=Ac.shape[0];trWW=float(Wc.multiply(Wc.T).sum())/nc
from scipy.optimize import brentq
be=lambda r:1-r*.5*trWW;tg=1+.5;fr=lambda r:be(r)*(sp_.IS(r)[0]+sp_.AS(r)[0])-(1+.5*float(Ac.multiply(Wc).sum())/nc)
r=brentq(fr,0,.9);rs=.5*float(Wc.multiply(Wc).sum())/(float(Wc.multiply(Wc).sum())+.5*float(Wc.multiply(Wc@Wc).sum()));P('Targeted rho',r,'implied',fr(r)+1.5,'; 2SLS share rho',rs,'implied',fr(rs)+1.5)
# exact randomization test: size by enumeration over all assignments
m=8;A8=(rgg(m,3,rng).toarray()>0)*1.;W8=A8/A8.sum(1,keepdims=True);D8=np.array(list(itertools.product([0,1],repeat=m)));a=rng.normal(size=m);S8=np.linalg.inv(np.eye(m)-.4*W8);pw=np.full(len(D8),1/len(D8))
e=a;st=lambda D,e:abs(((D-.5)@W8.T)@e);t=np.round(st(D8,e),12);pv=np.array([pw[t>=x].sum() for x in t]);P('Randomization test, P(p-value<=.05,.1,.25)',[float(pw[pv<=x+1e-12].sum()) for x in(.05,.1,.25)])
(ROOT/'results/check_theory3.txt').write_text('\n'.join(out)+'\n')
