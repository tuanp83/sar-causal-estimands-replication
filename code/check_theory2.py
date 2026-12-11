"""Further numerical checks: zero-diagonal W^2 with unequal own effects, unequal probabilities, Cor. 2 converse, Prop. S.1 with unequal own effects, Cor. 2(d), bound in Theorem 2."""
import numpy as np
from sarlib import *
rng=np.random.default_rng(4);out=[]
def P(*a):s=' '.join(str(x) for x in a);print(s);out.append(s)
ip=lambda A,B,v=1.:float((A*B*v).sum())
def est(T,W,Cs,Hs,v=1.):
    A=Cs+Hs;Q=np.array([[ip(a,b,v) for b in A] for a in A]);G=np.array([[ip(a,W@T,v)]+[ip(a,c,v) for c in Cs] for a in A]);g=np.array([ip(a,T,v) for a in A]);Qi=np.linalg.inv(Q)
    return np.linalg.solve(G.T@Qi@G,G.T@Qi@g)
n=40;A=rgg(n,5,rng).toarray();W=rownorm(A).toarray();I=np.eye(n);g=A.sum(1)/A.sum(1).mean();W2=W@W;W20=W2-np.diag(np.diag(W2));v=rng.uniform(.1,.25,n)
T=np.linalg.solve(I-.4*W,np.diag(g));P('SAR .4, unequal g: {W,W2}',est(T,W,[I],[W,W2])[0],'{W,W20}',est(T,W,[I],[W,W20],v)[0])
T=np.linalg.solve(I-.3*W,np.diag(g)+.3*W);P('SDM (.3,.,.3), unequal g: W2',est(T,W,[I,W],[W2]),'W20',est(T,W,[I,W],[W20],v))
# unequal probabilities, equal groups: instruments A V^-1 Dt give equality
k=4;J=np.kron(np.eye(10),np.ones((k,k)));Wg=(J-I)/(k-1);T=J*rng.normal(size=(n,n))+I
for nm,w in(('p-weighted',v),('V^-1 instruments',1.)):th=est(T,Wg,[I],[Wg],w);S=np.linalg.inv(I-th[0]*Wg);P('groups, unequal p,',nm,'ADE-ADI',np.trace(T)/n-th[1]*np.trace(S)/n,'ATE-ATI',T.sum()/n-th[1]/(1-th[0]))
# Prop S.1 with unequal own effects
Gm=A*rng.uniform(0,1,(n,n))*W;c=W.sum(0);G2=rng.normal(size=(n,n))/n
for e in(.1,.05,.025,.0125):
    T=np.diag(g)+e*Gm+e*e*G2;th=est(T,W,[I],[A]);S=np.linalg.inv(I-th[0]*W)
    P('Prop S.1 eps',e,'(ADI-ADE)/e^2',(th[1]*np.trace(S)/n-np.trace(T)/n)/e**2,'(ATI-first order)/e^2',(th[1]/(1-th[0])-g.mean()-e*Gm.sum()/n*g.sum()/(c@g))/e**2)
# Cor 2 converse: distance of S(r)' from span{I,W}
def dist(W,r):
    m=len(W);S=np.linalg.inv(np.eye(m)-r*W).T;B=np.c_[np.eye(m).ravel(),W.ravel()];return np.linalg.norm(S.ravel()-B@np.linalg.lstsq(B,S.ravel(),rcond=None)[0])
c3=np.roll(np.eye(3),1,1);R=rng.random((5,5));np.fill_diagonal(R,0);R/=R.sum(1,keepdims=True)
for nm,w in(('3-cycle',c3),('random',R),('contiguity',W),('equal groups',Wg)):P('Cor 2 distance',nm,[dist(w,r) for r in(.05,.2,.5)])
# Cor 2(d): value excluded by the condition [W,WT] != 0
W3=np.kron(np.eye(2),(np.ones((3,3))-np.eye(3))/2);T=np.eye(6)-2*W3;P('Cor 2(d), excluded value: [W,T],[W,WT]',ip(W3,T),ip(W3,W3@T))
# Theorem 2 (ii): representation with residual of projection
T=I+.4*W+.1*rng.normal(size=(n,n))*A;th=est(T,W,[I],[W],v);S=np.linalg.inv(I-th[0]*W);R=T-th[0]*W@T-th[1]*I;X=S.T@np.ones((n,n))/v
B=[I,W];co=np.linalg.solve([[ip(a,b,v) for b in B] for a in B],[ip(a,X,v) for a in B]);Xr=X-co[0]*I-co[1]*W;P('Theorem 2(ii):',T.sum()-th[1]*S.sum(),ip(Xr,R,v),'bound',(ip(Xr,Xr,v)*ip(R,R,v))**.5)
# Cor 2, direct effect: equal groups with interference between groups
for i in range(3):
    T=np.eye(n)+rng.normal(size=(n,n))*.2;th=est(T,Wg,[I],[Wg]);S=np.linalg.inv(I-th[0]*Wg);P('Cor 2 direct effect, interference between groups: ADE',np.trace(T)/n,'ADI',th[1]*np.trace(S)/n)
(ROOT/'results/check_theory2.txt').write_text('\n'.join(out)+'\n')
