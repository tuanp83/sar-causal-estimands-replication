"""Shock-level Wald intervals for rho* with kernels based on overlap, (9), and with the positive semidefinite part of the
indicator matrix of pairs within distance s. usage: mc6_kernels.py county|rgg400|rgg1600|reg3000 R"""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ.setdefault(k,'1')
import json,sys
from mc2_inference import *
Z95=1.959964
def graph6():return regular(int(name[3:]),4,np.random.default_rng(5)) if name.startswith('reg') else graph()
def setup(A,base):
    """Baselines: 'const' (a_i equal), 'low' (independent, standard deviation 0.25), 'iid', 'smooth'."""
    S=Setup(A,7,base=='smooth')
    if base in('const','low'):S.y0=(.25 if base=='low' else 0)*S.y0
    return S
def limits(S,m):
    """rho*, exact n Var and E[V_K] parts for outcomes linear in D: covariance matrix and mean of the psi_j at p=1/2."""
    T=Tmat(S,m);n=S.n;W=S.W;WT=W@T;r=float(W.multiply(T).sum()/W.multiply(WT).sum());be=np.trace(T-r*WT)/n;Rm=T-r*WT-be*np.eye(n)
    d=float(W.multiply(WT).sum())*v/n;Ph=np.asarray(W.T@Rm)/d;eb=S.y0+(T.sum(1)*P if m!='thres' else 0);eb=eb-r*(W@eb)-0.;eb=eb-eb.mean();f=np.asarray(W.T@eb)/d
    Cv=v*v*Ph*Ph.T;np.fill_diagonal(Cv,v*f*f+v*v*((Ph**2).sum(1)-np.diag(Ph)**2));return r,Cv,v*np.diag(Ph)
def job6(a):
    base,m,seed,reps,fp=a;A=graph6();S=setup(A,base);W=S.W;n=S.n;rng=np.random.default_rng(seed);C,H=specs(S)['sarW'];F=factors(A);Fp=[np.load(f'{fp}_{s}.npy',mmap_mode='r') for s in(1,2)];o=[]
    for _ in range(reps):
        D=(rng.random(n)<P)*1.;r=tsls(S.Y(m,D),D,P,W,C,H,None);q=r['psi'][:,0];o.append([r['th'][0],*[np.sqrt(V(q,f)[0,0]/n) for f in F],*[np.sqrt(((f.T@q)**2).sum())/n for f in Fp]])
    return base,m,np.array(o)
def nl6(a):
    base,seed=a;S=setup(graph6(),base);rng=np.random.default_rng(seed);W=S.W;acc=np.zeros(2);N=800 if S.n>2000 else 2500
    for _ in range(N):
        D=(rng.random(S.n)<P)*1.;Y=S.Y('nonl',D);z=W@(D-P);Yc=Y-Y.mean();acc+=np.array([z@Yc,z@(W@Yc)])/N
    return base,acc
if __name__=='__main__':
    import tempfile
    A=graph6();n=A.shape[0];E=A.nonzero();fp=os.path.join(tempfile.mkdtemp(),'pos');res={'kernels':{}};reg=name.startswith('reg')
    for s in(1,2):np.save(f'{fp}_{s}.npy',positive(A,s))
    for s in(1,2,3):
        K=kernel(A,s);res['kernels'][s]=dict(norm=float(sp.linalg.eigsh(K,1,return_eigenvectors=False)[0]),nbr=float(np.asarray(K[E]).mean()),ball=float(ball(A,s).sum()/n))
        if s<3:F=np.load(f'{fp}_{s}.npy');res['kernels'][s].update(pos_norm=float((F**2).sum(0).max()),pos_diag=float((F**2).sum(1).mean()))
    print(res['kernels'],flush=True)
    bases=('const','low','iid')+(('smooth',) if name=='county' else ()) if reg or name=='county' else('iid','smooth');ms=[m for m in NAMES if not(reg and m in('own','het'))];T={}
    with ProcessPoolExecutor(10) as ex:
        sims=list(ex.map(nl6,[(b,900+i) for b in bases for i in range(40)]))
        for b in bases:
            S=setup(A,b)
            for m in ms:
                if m=='nonl':x=np.mean([s[1] for s in sims if s[0]==b],0);T[b,m]=(float(x[0]/x[1]),None)
                elif b=='const' and m in('none','sar'):continue        # no residual variation
                elif m=='thres':Q=sp.csr_matrix(Tmat(S,m));T[b,m]=(float(S.W.multiply(Q).sum()/S.W.multiply(S.W@Q).sum()),None)
                else:
                    r,Cv,mu=limits(S,m);ex_=dict(var=float(Cv.sum()/n),V0=float((np.diag(Cv)+mu**2).mean()))
                    for s in(1,2,3):K=kernel(A,s);ex_[f'D{s}']=float(mu@(K@mu)/n);ex_[f'K{s}']=float(K.multiply(Cv).sum()/n)+ex_[f'D{s}']
                    for s in(1,2):F=np.load(f'{fp}_{s}.npy');ex_[f'P{s}']=float((np.einsum('ij,ij->',F,Cv@F)+((F.T@mu)**2).sum())/n)
                    T[b,m]=(r,ex_)
        B=20;L=list(ex.map(job6,[(b,m,5000+i,-(-R//B),fp) for(b,m) in T for i in range(B)]))
    for(b,m),(t,ex_) in T.items():
        X=np.vstack([x[2] for x in L if x[:2]==(b,m)]);er=abs(X[:,0]-t);s=X[:,1:];c=lambda q:dict(cov=float((er<=Z95*q).mean()),len=float(2*Z95*np.median(q)))
        e=dict(rho=t,R=len(X),sd=float(X[:,0].std()),exact=ex_,V0=c(s[:,0]),twoV0=c(2**.5*s[:,0]),**{f'K{i}':c(s[:,i]) for i in(1,2,3)},**{f'max{i}':c(s[:,:i+1].max(1)) for i in(1,2,3)},P1=c(s[:,4]),P2=c(s[:,5]),maxP1=c(np.maximum(s[:,0:2].max(1),s[:,4])),maxP2=c(np.maximum(s[:,0:3].max(1),s[:,4:6].max(1))))
        res[f'{b}|{m}']=e;print(b,m,f"rho {t:.3f} sd {e['sd']:.4f}",' '.join(f"{k}:{100*e[k]['cov']:.1f}/{e[k]['len']/e['V0']['len']:.2f}" for k in('V0','twoV0','K1','K2','K3','max2','max3','P1','P2','maxP1','maxP2')),{k:round(x/ex_['var'],2) for k,x in ex_.items()} if ex_ else '',flush=True)
    json.dump(res,open(ROOT/f'results/mc6_{name}.json','w'),indent=1)
