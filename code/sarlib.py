"""SAR/SDM by 2SLS in a randomized experiment: estimands, shock-level inference, tests.
Design: D_j independent Bernoulli(p). Notation follows the paper: instruments A_m Dt, Dt = D-p."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
for _d in (ROOT/'results',ROOT/'output'):_d.mkdir(exist_ok=True)
def rownorm(A):
    A=sp.csr_matrix(A,dtype=float); return sp.diags(1/np.asarray(A.sum(1)).ravel())@A
def torus(m):
    n=m*m;i=np.arange(n);r,c=i//m,i%m;R=[];C=[]
    for a,b in((1,0),(-1,0),(0,1),(0,-1)):R.append(i);C.append(((r+a)%m)*m+(c+b)%m)
    return sp.csr_matrix((np.ones(4*n),(np.concatenate(R),np.concatenate(C))),shape=(n,n))
def rgg(n,deg,rng):
    from scipy.spatial import cKDTree
    z=rng.random((n,2));t=cKDTree(z);r=np.sqrt(deg/(np.pi*n));P=np.array(list(t.query_pairs(r)))
    _,nn=t.query(z,2);iso=np.setdiff1d(np.arange(n),P.ravel());P=np.vstack([P]+[np.c_[iso,nn[iso,1]]])
    A=sp.csr_matrix((np.ones(len(P)),(P[:,0],P[:,1])),shape=(n,n));return ((A+A.T)>0).astype(float).tocsr()
def regular(n,k,rng):
    """Simple random k-regular graph: configuration model; loops and multiple edges are removed by random switches."""
    E=rng.permutation(np.repeat(np.arange(n),k)).reshape(-1,2)
    while True:
        c=E.min(1)*n+E.max(1);_,f=np.unique(c,return_index=True);bad=np.ones(len(E),bool);bad[f]=False;bad|=E[:,0]==E[:,1]
        if not bad.any():break
        for i in np.flatnonzero(bad):j=rng.integers(len(E));E[i,1],E[j,1]=E[j,1],E[i,1]
    A=sp.csr_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(n,n));return (A+A.T).tocsr()
def counties():
    """Queen contiguity of U.S. counties (neighbour list e80_queen in the R package spData); counties without neighbours dropped."""
    import csv
    with open(ROOT/'data/elect80_queen.csv') as f:
        r=csv.reader(f);h=next(r);E=np.array([[int(float(v)) for v in l[:2]] for l in r])
    i=E.min();n=E.max()-i+1
    A=sp.csr_matrix((np.ones(len(E)),(E[:,0]-i,E[:,1]-i)),shape=(n,n));A=((A+A.T)>0).astype(float).tocsr()
    k=np.flatnonzero(np.asarray(A.sum(1)).ravel()>0);return A[k][:,k].tocsr()
def ball(A,b):
    n=A.shape[0];B=sp.identity(n,format='csr');S=(A+B)
    for _ in range(b):B=((B@S)>0).astype(float)
    return B.tocsr()
def kernel(A,b):
    """K_jk=|N_b(j) n N_b(k)|/sqrt(|N_b(j)||N_b(k)|); positive semidefinite, unit diagonal. b=0: identity."""
    B=ball(A,b);d=sp.diags(1/np.sqrt(np.asarray(B.sum(1)).ravel()));return (d@B@B.T@d).tocsr()
def radius(A,smax=3):
    """Rule for the largest radius: the largest s<=smax with spectral norm of K^[s] at most n^(2/5), and at least one."""
    return max([s for s in range(1,smax+1) if sp.linalg.eigsh(kernel(A,s),1,return_eigenvectors=False)[0]<=A.shape[0]**.4],default=1)
def positive(A,b):
    """Factor F of the positive semidefinite part F F' of the indicator matrix of pairs within distance b."""
    l,U=np.linalg.eigh(ball(A,b).toarray());k=l>1e-9;return U[:,k]*np.sqrt(l[k])
def tsls(Y,D,p,W,C,H,kern,v=None):
    """Y on const, WY, C_l D; instruments C_l Dt, H_m Dt. Returns estimates, J parts, influence psi (n x k)."""
    n=len(Y);Dt=D-p;Am=C+H;dm=lambda a:a-a.mean(0)
    Z=np.column_stack([a@Dt for a in Am]);X=dm(np.column_stack([W@Y]+[c@Dt for c in C]));y=Y-Y.mean();Zd=dm(Z)
    G=Zd.T@X/n;Q=Zd.T@Zd/n;g=Zd.T@y/n;Qi=np.linalg.inv(Q);An=np.linalg.inv(G.T@Qi@G);th=An@G.T@Qi@g
    e=y-X@th;lam=Zd.T@e/n;b=Qi@lam;c=Qi@G@An
    Te=np.column_stack([a.T@e for a in Am]);psi=Te@c
    if len(Am)>len(C)+1:
        Zb=Zd@b;NX=sum(bm*(a.T@X) for bm,a in zip(b,Am));TZ=np.column_stack([a.T@Zb for a in Am])
        psi=psi+NX@An-TZ@c
    psi=Dt[:,None]*psi
    return dict(th=th,psi=psi,e=e,Z=Z,Zd=Zd,G=G,Q=Q,mom=Dt[:,None]*Te,lam=lam,X=X,y=y)
def se(psi,K=None):
    n=len(psi);V=(psi.T@psi if K is None else psi.T@(K@psi))/n;return np.sqrt(np.maximum(np.diag(np.atleast_2d(V)),0)/n)
def Vm(psi,K=None):
    n=len(psi);return (psi.T@psi if K is None else psi.T@(K@psi))/n
def jtest(r,gmm=True):
    """Two-step GMM J with shock-level moment variance."""
    from scipy.stats import chi2
    n=len(r['y']);S=r['mom'].T@r['mom']/n;Si=np.linalg.inv(S);G=r['G'];g=r['Zd'].T@r['y']/n
    t=np.linalg.solve(G.T@Si@G,G.T@Si@g);m=g-G@t;J=n*m@Si@m;df=len(g)-G.shape[1];return J,chi2.sf(J,df)
class Spectrum:
    """Traces of S(rho)=(I-rho W)^-1 for W=diag(1/k)A with A symmetric, by one eigendecomposition."""
    def __init__(s,A):
        import tempfile,os
        k=np.asarray(A.sum(1)).ravel();s.n=len(k);f=os.path.join(tempfile.gettempdir(),f'spec_{s.n}_{int(A.nnz)}_{int(k@np.arange(s.n))}.npz')
        if os.path.exists(f):z=np.load(f);s.l,s.f=z['l'],z['f'];return
        h=sp.diags(k**-.5);s.l,U=np.linalg.eigh((h@A@h).toarray());s.f=k@U**2;np.savez(f,l=s.l,f=s.f)
    def IS(s,r):return (1/(1-r*s.l)).sum()/s.n,(s.l/(1-r*s.l)**2).sum()/s.n          # tr(S)/n and derivative
    def AS(s,r):return (s.f*s.l/(1-r*s.l)).sum()/s.n,(s.f*s.l**2/(1-r*s.l)**2).sum()/s.n  # [A,S]/n and derivative
def impact(r,D,p,A,W,spec):
    """Design-based minus SAR-implied effects: average direct effect, and average effect of treating a unit and all
    its neighbours. Returns contrasts (2,) and influence terms (n x 2)."""
    from scipy.sparse.linalg import splu
    n=len(D);Dt=D-p;v=p*(1-p);rho,be=r['th'][:2]
    Se=splu(sp.csc_matrix(sp.identity(n)-rho*W)).solve(r['e']);ZI=Dt;ZN=Dt+A@Dt
    d=np.array([ZI@Se,ZN@Se])/(n*v);i,di=spec.IS(rho);a,da=spec.AS(rho)
    P=np.column_stack([Dt/v*Se,Dt/v*(Se+A.T@Se)])-r['psi'][:,[0]]*be*np.array([di,di+da])-r['psi'][:,[1]]*np.array([i,i+a])
    return d,P
def partial(C,H):
    """H minus its projection on span(C) in the inner product sum_ij A_ij B_ij (equal p)."""
    ip=lambda a,b:float(a.multiply(b).sum());Q=np.array([[ip(a,b) for b in C] for a in C]);c=np.linalg.solve(Q,[ip(a,H) for a in C])
    for ci,a in zip(c,C):H=H-ci*a
    return H.tocsr()
def moments(Y,D,p,W,C,Hts):
    """Shock-level terms of the moments <H,T-rWT>: arrays psi_y, psi_w (n x m); Hts are partialled instruments."""
    n=len(Y);Dt=D-p;X=np.column_stack([np.ones(n)]+[c@Dt for c in C]);B=np.column_stack([Y,W@Y])
    E=B-X@np.linalg.lstsq(X,B,rcond=None)[0]
    return np.column_stack([Dt*(h.T@E[:,0]) for h in Hts]),np.column_stack([Dt*(h.T@E[:,1]) for h in Hts])
def ar_stat(py,pw,r,K=None):
    q=py-r*pw;n=len(q);g=q.mean(0);V=Vm(q,K);return n*g@np.linalg.solve(V,g)
def ar_set(py,pw,K=None,crit=3.841459):
    """Closed-form inversion of the one-moment statistic: returns (type,lo,hi), type in interval/complement/line."""
    n=len(py);gy,gw=py[:,0].mean(),pw[:,0].mean();V=Vm(np.column_stack([py[:,0],pw[:,0]]),K)
    a=n*gw**2-crit*V[1,1];b=-2*(n*gy*gw-crit*V[0,1]);c=n*gy**2-crit*V[0,0];d=b*b-4*a*c
    if a>0:return ('interval',(-b-d**.5)/(2*a),(-b+d**.5)/(2*a))
    if d<0:return ('line',-np.inf,np.inf)
    return ('complement',(-b+d**.5)/(2*a),(-b-d**.5)/(2*a))
def jcue(py,pw,K=None):
    """Continuously updated overidentification statistic over |r|<=3, chi-square with m-1 degrees of freedom."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import chi2
    f=lambda r:ar_stat(py,pw,r,K);g=np.linspace(-3,3,121);v=[f(r) for r in g];i=int(np.argmin(v))
    o=minimize_scalar(f,bounds=(g[max(i-1,0)],g[min(i+1,120)]),method='bounded');J=min(o.fun,v[i]);return J,chi2.sf(J,py.shape[1]-1)
