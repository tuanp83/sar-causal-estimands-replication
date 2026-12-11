"""Numerical checks of the statements in the paper (exact algebra, small graphs). Output: results/check_theory.txt"""
import numpy as np, itertools
from sarlib import *
rng=np.random.default_rng(3);out=[]
def P(*a):s=' '.join(str(x) for x in a);print(s);out.append(s)
ip=lambda A,B,v:float((A*B*v).sum())
def est(T,W,Cs,Hs,v):
    A=Cs+Hs;Q=np.array([[ip(a,b,v) for b in A] for a in A]);G=np.array([[ip(a,W@T,v)]+[ip(a,c,v) for c in Cs] for a in A]);g=np.array([ip(a,T,v) for a in A]);Qi=np.linalg.inv(Q)
    return np.linalg.solve(G.T@Qi@G,G.T@Qi@g)
A=rgg(60,5,rng).toarray();W=rownorm(A).toarray();n=60;I=np.eye(n);v=rng.uniform(.1,.25,n)
# Prop 1(b): overidentified representation
T=I+.4*W+.1*rng.normal(size=(n,n))*A;th=est(T,W,[I],[W,W@W],v);B=[I,W,W@W]
pr=lambda X,B:sum(c*b for c,b in zip(np.linalg.solve([[ip(a,b,v) for b in B] for a in B],[ip(a,X,v) for a in B]),B))
PP=pr(W@T,B);Ht=PP-pr(PP,[I]);P('Prop 1:',th[0],ip(Ht,T,v)/ip(Ht,W@T,v),ip(Ht,T,v)/ip(Ht,Ht,v))
# Theorem 1: nonlinear response, exact enumeration on 9 units
m=9;A9=(rgg(m,3,rng).toarray()>0)*1.;W9=A9/A9.sum(1,keepdims=True);a=rng.normal(size=m);s_=rng.uniform(.3,.9,m);pr9=rng.uniform(.3,.7,m)
def Y9(d):
    y=np.zeros(m)
    for _ in range(400):y=a+d*(1+.3*np.tanh(W9@y))+s_*np.tanh(W9@y)
    return y
DD=np.array(list(itertools.product([0,1],repeat=m)));YY=np.array([Y9(d) for d in DD]);pw=np.prod(np.where(DD==1,pr9,1-pr9),1);ix={tuple(d):i for i,d in enumerate(DD)}
T9=np.zeros((m,m))
for j in range(m):
    i1=[ix[tuple(np.where(np.arange(m)==j,1,d))] for d in DD];i0=[ix[tuple(np.where(np.arange(m)==j,0,d))] for d in DD];T9[:,j]=pw@(YY[i1]-YY[i0])
v9=pr9*(1-pr9);rho=ip(W9,T9,v9)/ip(W9,W9@T9,v9);gl,gw=np.polynomial.legendre.leggauss(40);num=den=0
for j in range(m):
    for q,d in enumerate(DD):
        d1=d.copy();d1[j]=1;d0=d.copy();d0[j]=0;s1=W9@YY[ix[tuple(d1)]];s0=W9@YY[ix[tuple(d0)]]
        for i in range(m):
            if W9[i,j]==0:continue
            s=(s1[i]+s0[i])/2+(s1[i]-s0[i])/2*gl;dm=(s_[i]+.3*d[i])/np.cosh(s)**2
            num+=pw[q]*W9[i,j]*v9[j]*(gw@dm)*(s1[i]-s0[i])/2;den+=pw[q]*W9[i,j]*v9[j]*(s1[i]-s0[i])
P('Theorem 1 (nonlinear):',rho,num/den)
# Theorem 1(iii)
g,c,b=rng.uniform(.5,1.5,n),rng.uniform(0,.6,n),rng.uniform(0,.7,n);T=np.linalg.solve(I-b[:,None]*W,np.diag(g)+c[:,None]*W)
Ht=W@W-pr(W@W,[I,W]);om=(Ht*(W@T)*v).sum(1);P('Theorem 1(iii), SDM:',est(T,W,[I,W],[W@W],v)[0],(b@om+(g*np.diag(Ht)*v).sum()+c@((Ht*W*v).sum(1)))/om.sum())
# Theorem 2: identity, and equality for equal-size groups with arbitrary within-group T
T=I+.4*W+.1*rng.normal(size=(n,n))*A;th=est(T,W,[I],[W],v);S=np.linalg.inv(I-th[0]*W);R=T-th[0]*W@T-th[1]*I;M=rng.normal(size=(n,n))
P('Theorem 2 identity:',(M*(T-th[1]*S)).sum(),((S.T@M)*R).sum(),'moments',ip(I,R,v),ip(W,R,v))
k=5;J=np.kron(np.eye(12),np.ones((k,k)));Wg=(J-I)/(k-1);Tg=J*rng.normal(size=(n,n))+I;e1=np.ones(n)*.25;th=est(Tg,Wg,[I],[Wg],e1);S=np.linalg.inv(I-th[0]*Wg)
P('Equal groups: theta',th,'ADE',np.trace(Tg)/n,'ADI',th[1]*np.trace(S)/n,'ATE',Tg.sum()/n,'ATI',th[1]/(1-th[0]))
# Prop S.1: first-order agreement; spillovers confined to neighbours, arbitrary pattern
Gm=A*rng.uniform(0,1,(n,n))*W
for eps in(.2,.1,.05,.025):
    T=I+eps*Gm;r=[]
    for H in(W,A):th=est(T,W,[I],[H],np.ones(n));r.append(th[1]/(1-th[0])-T.sum()/n)
    P('Prop S.1: eps',eps,'ATI-ATE share',round(r[0]/eps,5),'(x1/eps)  number',round(r[1]/eps**2,5),'(x1/eps^2)')
# Theorem 4(iv): variance identity for linear outcomes by enumeration
m=9;I9=np.eye(m);T=I9+.5*W9+.2*rng.normal(size=(m,m));mu=rng.normal(size=m);N=rng.normal(size=(m,m));Rr=rng.normal(size=(m,m));Dt=DD-pr9;e=mu+Dt@Rr.T
psi=Dt*(e@N);F=psi.sum(1);VF=pw@F**2-(pw@F)**2;Aa=N.T@Rr;X=np.outer(v9,v9)*Aa*Aa.T;E2=(pw@psi**2).sum()
P('Theorem 4(iv):',VF,E2+X.sum()-np.trace(X)-(v9**2*np.diag(Aa)**2).sum(),'bound',2*E2)
(ROOT/'results/check_theory.txt').write_text('\n'.join(out)+'\n')
