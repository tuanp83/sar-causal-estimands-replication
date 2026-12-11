"""Nonlinear response without noise (a_i equal): share of the variance of rho-hat, n^{-1} sum_{j,k} Cov(psi_j,psi_k), that is
due to pairs of shocks within path distance 0,...,6. usage: mc7_distance.py county|reg3000 N"""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ.setdefault(k,'1')
import json,sys
from mc6_kernels import *
def draw(a):
    seed,reps,c=a;S=setup(graph6(),'const');W=S.W;n=S.n;rng=np.random.default_rng(seed);o=[]
    for _ in range(reps):
        D=(rng.random(n)<P)*1.;Y=S.Y('nonl',D);w=W@Y;z=D-P
        if c is None:g=W.T@z;o.append([g@(Y-Y.mean()),g@(w-w.mean()),z@Y,z@w,Y.mean(),w.mean()])
        else:o.append(z*(W.T@(Y-c[0]*w-c[1]*z-c[2])))
    return np.array(o)
if __name__=='__main__':
    R=-(-int(sys.argv[2])//40);A=graph6();n=A.shape[0]
    with ProcessPoolExecutor(10) as ex:
        m=np.vstack(list(ex.map(draw,[(7000+i,R,None) for i in range(40)]))).mean(0);r=m[0]/m[1];c=(r,(m[2]-r*m[3])/(n*v),m[4]-r*m[5])
        X=np.vstack(list(ex.map(draw,[(8000+i,R,c) for i in range(40)])))
    X=X-X.mean(0);X=X.astype(np.float32);Cv=X.T@X/(len(X)-1);tot=float(X.sum(1).var(ddof=1));I=(sp.identity(n)+A).tocsr();B=sp.identity(n,format='csr');o=[];q=[]
    for s in range(7):
        M=B.tocoo();o.append(float(Cv[M.row,M.col].sum())/tot)
        B=((B@I)>0).astype(float).tocsr()
    h=np.array_split(np.arange(len(X)),10)                                  # batch standard errors
    for s in(2,4):
        B=sp.identity(n,format='csr')
        for _ in range(s):B=((B@I)>0).astype(float).tocsr()
        q.append(float(np.std([(X[b]*(B@X[b].T).T).sum()/len(b)/X[b].sum(1).var() for b in h],ddof=1)/10**.5))
    print(name,'assignments',len(X),'rho*',round(r,3),'share within distance 0..6',np.round(o,3),'s.e. at 2 and 4',np.round(q,3))
    json.dump(dict(rho=r,share=o,se=q,N=len(X)),open(ROOT/f'results/mc7_{name}.json','w'),indent=1)
