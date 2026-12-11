"""Checks of Proposition 2 (bound and its attainment), of the linear representation of the corrected total effect
(Proposition 5), of unbiasedness for fixed coefficients, and of the variance bound with the root-mean-square row sum of K, which is at most its spectral norm."""
from models import *
rng=np.random.default_rng(1);f=lambda a,b:float((a*b).sum())
def parts(X):d=np.diag(np.diag(X));return d,X-d
def resid(X,H):
    B=np.column_stack([h.ravel() for h in H]);return X-(B@np.linalg.lstsq(B,X.ravel(),rcond=None)[0]).reshape(X.shape)
A=rgg(150,5,rng);W=rownorm(A).toarray();n=len(W);I=np.eye(n);W2=W@W;W2-=np.diag(np.diag(W2));print('--- bound of Proposition 2: value, bound')
for nm,B,H in(('SAR',[I],W),('SDM',[I,W],W2)):
    for tag,M in(('direct',I),('unit and neighbours',I+A.toarray())):
        rho=.45;th=[1.,.2][:len(B)];S0=np.linalg.inv(I-rho*W);Hs=B+[H];X=resid(S0.T@M,Hs);Xd,Xo=parts(X);nr=lambda a:f(a,a)**.5
        bd=lambda R:(nr(Xd)*nr(parts(R)[0])+nr(Xo)*nr(parts(R)[1]))/n
        def solve_est(T):
            G=np.array([[f(h,W@T)]+[f(h,b) for b in B] for h in Hs]);return np.linalg.solve(G,[f(h,T) for h in Hs])
        for lab,R in(('random ',resid(rng.normal(size=(n,n))*(rng.random((n,n))<.05),Hs)),('extreme',.3*n**.5*Xd/nr(Xd)+.1*n**.5*Xo/nr(Xo))):
            T=S0@(sum(a*b for a,b in zip(th,B))+R);t=solve_est(T);TS=np.linalg.inv(I-t[0]*W)@sum(a*b for a,b in zip(t[1:],B));print(f'{nm:4s}{tag:20s}{lab} rho* {t[0]:.6f}  |diff| {abs(f(M,T)-f(M,TS))/n:.10f}  bound {bd(R):.10f}')
print('--- expectation of tau_M(theta) without covariates over all 2^10 assignments, fixed theta')
a=rgg(10,3,rng);w=rownorm(a).toarray();k=10;M=(np.eye(k)+a.toarray());y0=rng.normal(size=k);G=rng.normal(size=(k,k,k))*.2;T0=rng.normal(size=(k,k));p=.3
Ds=((np.arange(2**k)[:,None]>>np.arange(k))&1).astype(float);pr=np.prod(np.where(Ds==1,p,1-p),1);Yf=lambda D:y0+T0@D+np.einsum('ijk,j,k->i',G,D,D)+np.tanh(T0.T@D)
YY=np.array([Yf(D) for D in Ds]);Dt=Ds-p;Te=(YY*pr[:,None]).T@Dt/(p*(1-p))
for r,b in((0,0),(.3,1),(.8,-2)):
    Tt=b*np.linalg.inv(np.eye(k)-r*w);est=(f(M,Tt)+np.einsum('ti,ti->t',Dt@M.T/(p*(1-p)),YY-Dt@Tt.T))/k;print(f'theta=({r},{b}): {pr@est:.12f}   target {f(M,Te)/k:.12f}')
print('--- linear representation of tau_s: s.d. of sqrt(n)(tau_s-limit), of its linear term, and correlation; 400 draws')
for N in(400,1600):
    S=Setup(rgg(N,6,np.random.default_rng(5)),7,False);W=S.W;n=S.n;v=.25;T=Tmat(S,'sdm');WT=W@T;r=float(W.multiply(T).sum()/W.multiply(WT).sum());b=np.trace(T-r*WT)/n;Si=np.linalg.inv(np.eye(n)-r*W.toarray());TS=b*Si;mu=S.y0+T@np.full(n,.5);mu0=mu-mu.mean()
    h=f(W.toarray(),WT)/n;IS=np.eye(n)*1.;tW=np.trace(WT)/n
    for s in(1,2):
        M=ball(S.A,s);J=lambda Z:(Z.sum()-float(M.multiply(Z).sum()))/n;tau=TS.sum()/n+float(M.multiply(T-TS).sum())/n;d1,d2=J(Si@(W@TS)),J(Si);A1=[];A2=[]
        g=np.random.default_rng(9)
        for _ in range(400):
            D=(g.random(n)<.5)*1.;Dt=D-.5;Y=S.Y('sdm',D);X=tsls(Y,D,.5,W,[sp.identity(n,format='csr')],[W],None);rh,bh=X['th'];e=X['e'];Sh=splu(sp.csc_matrix(sp.identity(n)-rh*W));u=Sh.solve(e);u-=u.mean()
            tot=bh/(1-rh)+(Dt/v)@(M.T@u)/n;A1.append(n**.5*(tot-tau))
            es=Y-r*(W@Y)-b*Dt;es=es-(mu-r*(W@mu)).mean();xi=Y-TS@Dt-mu.mean();ph=Dt/v*(M.T@xi);p0=Dt*(W.T@es)/(v*h);p1=Dt*es/v-tW*p0
            A2.append((ph.sum()-float(M.multiply(T-TS).sum())+d1*p0.sum()+d2*p1.sum())/n**.5)
        print(f'n={N} s={s}: {np.std(A1):.3f} {np.std(A2):.3f} corr {np.corrcoef(A1,A2)[0,1]:.4f} mean difference {np.mean(A1)-np.mean(A2):.3f}')
print('--- Var(V_K) relative to rms(K)^2/n, network with hubs (independent psi): ratio should stay bounded; rms and largest row sum of |K|')
for N in(500,2000,8000):
    q=int(N**.4);i=np.arange(N);hub=np.zeros(N,int);E=sp.csr_matrix((np.ones(N),(i,(i+1)%N)),shape=(N,N));m=int(N**.6);E=E+sp.csr_matrix((np.ones(m),(np.zeros(m,int),np.arange(2,m+2))),shape=(N,N));a=((E+E.T)>0).astype(float).tocsr()
    K=kernel(a,1);kr=np.asarray(abs(K).sum(1)).ravel();rm=(kr**2).mean()**.5;g=np.random.default_rng(3);z=g.normal(size=N);vs=[]
    for _ in range(400):q_=(g.integers(0,2,N)-.5)*z;vs.append(q_@(K@q_)/N)
    print(f'n={N}: rms {rm:.1f} max {kr.max():.1f} sqrt(n) {N**.5:.1f}  Var*n/rms^2 {np.var(vs)*N/rm**2:.4f}  mean {np.mean(vs):.4f} target {(z**2).mean()/4:.4f}')
