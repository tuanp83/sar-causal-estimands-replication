"""Coverage and length of intervals for rho*, overidentification test, and model-assisted effects.
usage: mc2_inference.py county|rgg400|rgg1600 R"""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import chi2
from scipy.sparse.linalg import splu
from models import *
P=.5;v=P*(1-P);name=sys.argv[1];R=int(sys.argv[2]);CR=3.841459;SS=(0,1,2,3)
def graph():
    if name=='county':return counties()
    return rgg(int(name[3:]),6,np.random.default_rng(5))
def unit_se(r):
    """Conventional homoskedastic and unit-level heteroskedasticity-robust 2SLS standard errors of rho."""
    n=len(r['y']);G,Q=r['G'],r['Q'];Qi=np.linalg.inv(Q);An=np.linalg.inv(G.T@Qi@G);Xh=r['Zd']@Qi@G
    u=r['e'];s2=u@u/(n-Xh.shape[1]-1);B=An@((Xh*u[:,None]**2).T@Xh/n)@An
    return np.sqrt(s2*An[0,0]/n),np.sqrt(B[0,0]/n)
def factors(A):
    """Square roots F_s of the kernels, K_s = F_s F_s'; s=0 is the identity."""
    F=[None]
    for s in SS[1:]:B=ball(A,s);F.append((sp.diags(1/np.sqrt(np.asarray(B.sum(1)).ravel()))@B).tocsr())
    return F
def V(q,F):
    q=q if q.ndim==2 else q[:,None];z=q if F is None else F.T@q;return z.T@z/len(q)
def quad(gy,gw,Vs,n):
    """{r: AR(r)<=crit} for one kernel: (bounded, lo, hi)."""
    a=n*gw**2-CR*Vs[1,1];b=-2*(n*gy*gw-CR*Vs[0,1]);c=n*gy**2-CR*Vs[0,0];d=b*b-4*a*c
    return (True,(-b-d**.5)/(2*a),(-b+d**.5)/(2*a)) if a>0 else (False,-np.inf,np.inf)
class Implied:
    """[M,S(rho)]/n and its derivative for W=diag(1/k)A with A symmetric."""
    def __init__(s,A,Ms):
        k=np.asarray(A.sum(1)).ravel();h=sp.diags(k**-.5);s.l,U=np.linalg.eigh((h@A@h).toarray());s.f=[(U*(h@M@sp.diags(k**.5)@U)).sum(0)/len(k) for M in Ms]
    def __call__(s,i,r):d=1-r*s.l;return (s.f[i]/d).sum(),(s.f[i]*s.l/d**2).sum()
def targets(A):return [(sp.identity(A.shape[0])+A).tocsr(),ball(A,2)]
def job(a):
    smooth,m,seed,reps,t,imp=a;S=Setup(graph(),7,smooth);W=S.W;n=S.n;rng=np.random.default_rng(seed);sp_=specs(S);F=factors(S.A);I=sp.identity(n,format='csr');Ms=targets(S.A);o=[];J=[];E=[]
    HT={k:[partial(sp_[k][0],h) for h in sp_[k][1]] for k in('sarW','sarWW')}
    for _ in range(reps):
        D=(rng.random(n)<P)*1.;Dt=D-P;Y=S.Y(m,D);C,H=sp_['sarW'];r=tsls(Y,D,P,W,C,H,None);rho,be=r['th'];q=r['psi']
        row=[rho,*unit_se(r)]+[np.sqrt(V(q[:,0],f)[0,0]/n) for f in F]
        py,pw=moments(Y,D,P,W,C,HT['sarW']);z=np.column_stack([py,pw]);gy,gw=z.mean(0);VV=[V(z,f) for f in F]
        row+=[n*(gy-t*gw)**2/(x[0,0]-2*t*x[0,1]+t*t*x[1,1]) for x in VV]+[n*gw**2/x[1,1] for x in VV]
        st=[quad(gy,gw,x,n) for x in VV]
        for x in st:row+=[x[0],x[2]-x[1] if x[0] else np.inf]
        b=all(x[0] for x in st);row+=[b,max(x[2] for x in st)-min(x[1] for x in st) if b else np.inf]
        for k in SS:                                                     # union of the sets for s<=k
            b=all(x[0] for x in st[:k+1]);row+=[b,max(x[2] for x in st[:k+1])-min(x[1] for x in st[:k+1]) if b else np.inf]
        o.append(row)
        py,pw=moments(Y,D,P,W,sp_['sarWW'][0],HT['sarWW']);J.append([jcue2(py,pw,f) for f in F])
        Yc=Y-Y.mean();e=[abs(rho)<.99]
        u=splu(sp.csc_matrix(I-rho*W)).solve(r['e']);u=u-u.mean()
        for i,M in enumerate(Ms):
            s0,ds=imp(i,rho);ph=Dt/v*(M.T@u);p0=Dt/v*(M.T@Yc);g=ph-q[:,0]*be*ds-q[:,1]*s0
            e+=[be*s0,be*s0+ph.mean(),p0.mean()]+[np.sqrt(V(ph,f)[0,0]/n) for f in F]+[ph.mean()]+[np.sqrt(V(g,f)[0,0]/n) for f in F]
        E.append(e)
    return smooth,m,np.array(o,float),np.array(J),np.array(E,float)
def jcue2(py,pw,F):
    """Continuously updated J over |r|<=3 for one kernel; returns the minimum."""
    from scipy.optimize import minimize_scalar
    n=len(py);z=np.column_stack([py,pw]);g=z.mean(0);B=V(z,F);k=py.shape[1];a,b=g[:k],g[k:];A1,A2,A3=B[:k,:k],B[:k,k:]+B[k:,:k],B[k:,k:]
    f=lambda r:n*(a-r*b)@np.linalg.solve(A1-r*A2+r*r*A3,a-r*b);G=np.linspace(-3,3,121);vv=[f(r) for r in G];i=int(np.argmin(vv))
    return min(minimize_scalar(f,bounds=(G[max(i-1,0)],G[min(i+1,120)]),method='bounded').fun,vv[i])
def nl(a):
    """Nonlinear response: estimand and effects by simulation."""
    sm,seed=a;S=Setup(graph(),7,sm);Ms=targets(S.A);rng=np.random.default_rng(seed);W=S.W;acc=np.zeros(4);N=1000 if S.n>2000 else 3000
    for _ in range(N):
        D=(rng.random(S.n)<P)*1.;Y=S.Y('nonl',D);Yc=Y-Y.mean();Dt=D-P;z=W@Dt;acc+=np.array([z@Yc,z@(W@Yc),*[(M@Dt)@Yc/(S.n*v) for M in Ms]])/N
    return sm,acc
if __name__=='__main__':
    A=graph();Ms=targets(A);imp=Implied(A,Ms);T={};res={}
    for sm in(True,False):
        S=Setup(A,7,sm)
        for m in NAMES:
            if m=='nonl':continue
            Q=sp.csr_matrix(Tmat(S,m));T[sm,m]=(float(S.W.multiply(Q).sum()/S.W.multiply(S.W@Q).sum()),[float(M.multiply(Q).sum())/S.n for M in Ms])
    with ProcessPoolExecutor(10) as ex:
        sims=list(ex.map(nl,[(sm,900+i) for sm in(True,False) for i in range(44)]))
        for sm in(True,False):x=np.mean([s[1] for s in sims if s[0]==sm],0);T[sm,'nonl']=(x[0]/x[1],list(x[2:]))
        B=22;L=list(ex.map(job,[(sm,m,5000+i,-(-R//B),t[0],imp) for (sm,m),t in T.items() for i in range(B)]))
    for (sm,m),(t,eff) in T.items():
        l=[x for x in L if x[0]==sm and x[1]==m];X,Jv,E=[np.vstack([x[i] for x in l]) for i in(2,3,4)];key=('smooth' if sm else 'iid')+'|'+m;se=X[:,1:7];mx=se[:,2:6].max(1);er=abs(X[:,0]-t)
        e=dict(th=t,R=len(X),sd=float(X[:,0].std()),cov=[float((er<=1.959964*s).mean()) for s in(*se.T,mx)],wlen=[float(2*1.959964*np.median(s)) for s in(*se.T,mx)],
            ar=[float((X[:,7+i]<=CR).mean()) for i in range(4)]+[float((X[:,7:11].min(1)<=CR).mean())],F=[float(np.median(X[:,11+i])) for i in range(4)],Flow=float((X[:,11]<10).mean()),
            bounded=[float(X[:,15+2*i].mean()) for i in range(5)],arlen=[float(np.median(X[:,16+2*i])) for i in range(5)],J=[float((chi2.sf(Jv[:,i],1)<.05).mean()) for i in range(4)]+[float((chi2.sf(Jv.min(1),1)<.05).mean())])
        # maximum over the kernels with s<=b, b=0,...,3
        e['max']={b:dict(wald=float((er<=1.959964*se[:,2:3+b].max(1)).mean()),wlen=float(2*1.959964*np.median(se[:,2:3+b].max(1))),ar=float((X[:,7:8+b].min(1)<=CR).mean()),bounded=float(X[:,25+2*b].mean()),arlen=float(np.median(X[:,26+2*b]))) for b in SS}
        ok=E[:,0]==1;e['share_ok']=float(ok.mean());e['M']=[]
        for i in range(2):
            c=E[:,1+12*i:13+12*i];k=c[ok] if ok.mean()>.5 else None;d=dict(true=eff[i],design=dict(mean=float(c[:,2].mean()),sd=float(c[:,2].std())))
            if k is not None:
                d.update(implied=dict(mean=float(k[:,0].mean()),sd=float(k[:,0].std())),assisted=dict(mean=float(k[:,1].mean()),sd=float(k[:,1].std()),cov=[float((abs(k[:,1]-eff[i])<=1.959964*s).mean()) for s in(*k[:,3:7].T,k[:,3:7].max(1))]),
                    rej=[float((abs(k[:,7])>1.959964*s).mean()) for s in(*k[:,8:12].T,k[:,8:12].max(1))],design_ok_sd=float(k[:,2].std()))
            e['M'].append(d)
        res[key]=e;print(key,json.dumps(e),flush=True)
    json.dump(res,open(ROOT/f'results/mc2_{name}.json','w'),indent=1)
