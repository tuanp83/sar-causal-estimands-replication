"""Average effects without omission of samples: assisted and corrected total effects, comparison test, and choice of the
largest kernel radius. Uses the same assignments as mc2_inference.py (same seeds).
The 2SLS estimate of rho is trimmed to [-0.99,0.99], the own effect is recomputed given the trimmed value, and all samples are kept.
usage: mc5_effects.py county|rgg400|rgg1600 R"""
import json,sys
from mc2_inference import *          # reads the same command line: name, R
TR=.99;FIX=(.3,1.)                   # trimming point; coefficients fixed in advance
def corrected(T,W,Ms,r):
    """Exact limits for a known effect matrix: ATE, n^-1[M,T], and tau_s = ATI + n^-1[M_s,T-T(theta*)]."""
    n=W.shape[0];WT=W@T;b=np.trace(T-r*WT)/n;Ts=b*np.linalg.inv(np.eye(n)-r*W.toarray());m=lambda M,Z:float(M.multiply(Z).sum())/n
    return dict(ate=T.sum()/n,ati=Ts.sum()/n,eff=[m(M,T) for M in Ms],tau=[Ts.sum()/n+m(M,T-Ts) for M in Ms])
def nl5(a):
    """Moments for the nonlinear response; the total effect is a central difference in p with common uniforms."""
    sm,seed=a;S=Setup(graph(),7,sm);Ms=targets(S.A);rng=np.random.default_rng(seed);W=S.W;n=S.n;acc=np.zeros(7);N=500 if n>2000 else 2000;h=.02
    for _ in range(N):
        u=rng.random(n);D=(u<P)*1.;Y=S.Y('nonl',D);Yc=Y-Y.mean();Dt=D-P;z=W@Dt;WY=W@Yc
        acc+=np.array([z@Yc,z@WY,Dt@Yc/(n*v),Dt@WY/(n*v),*[(M@Dt)@Yc/(n*v) for M in Ms],(S.Y('nonl',(u<P+h)*1.)-S.Y('nonl',(u<P-h)*1.)).mean()/(2*h)])/N
    return sm,acc
def job5(a):
    smooth,m,seed,reps,t,imp=a;S=Setup(graph(),7,smooth);W=S.W;n=S.n;rng=np.random.default_rng(seed);sp_=specs(S);F=factors(S.A);I=sp.identity(n,format='csr');Ms=targets(S.A);out=[]
    C,H=sp_['sarW'];HT=[partial(C,h) for h in H];ses=lambda q:[np.sqrt(V(q,f)[0,0]/n) for f in F]
    for _ in range(reps):
        D=(rng.random(n)<P)*1.;Dt=D-P;Y=S.Y(m,D);r=tsls(Y,D,P,W,C,H,None);q=r['psi'];rho=r['th'][0];X,y=r['X'],r['y'];dc=Dt-Dt.mean()
        row=[rho,*ses(q[:,0])]
        py,pw=moments(Y,D,P,W,C,HT);z=np.column_stack([py,pw]);gy,gw=z.mean(0);row+=[n*(gy-t*gw)**2/(x[0,0]-2*t*x[0,1]+t*t*x[1,1]) for x in(V(z,f) for f in F)]
        rt=np.clip(rho,-TR,TR);bt=dc@(y-rt*X[:,0])/(dc@dc)
        for k,(ro,be) in enumerate(((rt,bt),FIX,(0.,0.))):
            e=y-ro*X[:,0]-be*dc;u=splu(sp.csc_matrix(I-ro*W)).solve(e) if ro else e;u=u-u.mean()      # residual xi(theta)=S(rho)e
            for i,M in enumerate(Ms):
                s0,ds=imp(i,ro);ph=Dt/v*(M.T@u);row+=[be*s0,be*s0+ph.mean(),*ses(ph)]                  # implied, assisted, s.e.
                if k==0:
                    g=ph-q[:,0]*be*ds-q[:,1]*s0;row+=[ph.mean(),*ses(g)]                              # comparison of effects
                    tot=be/(1-ro);g=ph+q[:,0]*(be/(1-ro)**2-be*ds)+q[:,1]*(1/(1-ro)-s0);row+=[tot+ph.mean(),*ses(g)]   # corrected total effect
            if k==0:row+=[tot,*ses(q[:,0]*be/(1-ro)**2+q[:,1]/(1-ro))]                                # implied total effect
        out.append(row)
    return smooth,m,np.array(out,float)
if __name__=='__main__':
    A=graph();W=rownorm(A);Ms=targets(A);imp=Implied(A,Ms);T={};res={};ms=[m for m in NAMES]
    with ProcessPoolExecutor(10) as ex:
        sims=list(ex.map(nl5,[(sm,7000+i) for sm in(True,False) for i in range(40)]))
        for sm in(True,False):
            S=Setup(A,7,sm)
            for m in ms:
                if m=='nonl':
                    x=np.mean([s[1] for s in sims if s[0]==sm],0);r=x[0]/x[1];b=x[2]-r*x[3];ti=b/(1-r)
                    T[sm,m]=(r,dict(ate=x[6],ati=ti,eff=list(x[4:6]),tau=[ti+x[4+i]-b*imp(i,r)[0] for i in range(2)]))
                else:
                    Q=Tmat(S,m);r=float(W.multiply(Q).sum()/W.multiply(W@Q).sum());T[sm,m]=(r,corrected(Q,W,Ms,r))
        B=22;L=list(ex.map(job5,[(sm,m,5000+i,-(-R//B),t[0],imp) for (sm,m),t in T.items() for i in range(B)]))
    c95=lambda est,s,tr:float((abs(est-tr)<=1.959964*s).mean())
    for (sm,m),(t,ex_) in T.items():
        X=np.vstack([x[2] for x in L if x[0]==sm and x[1]==m]);key=('smooth' if sm else 'iid')+'|'+m;ok=abs(X[:,0])<TR;j=0
        def take(k):
            global j
            a=X[:,j:j+k];j+=k;return a
        rho=take(1)[:,0];sr=take(4);ar=take(4);er=abs(rho-t);mm=lambda s,b:s[:,:b+1].max(1)
        e=dict(rho=t,**ex_,R=len(X),trimmed=float(1-ok.mean()),wald={b:float((er<=1.959964*mm(sr,b)).mean()) for b in(0,1,2,3)},ar={b:float((ar[:,:b+1].min(1)<=CR).mean()) for b in(0,1,2,3)},wlen={b:float(2*1.959964*np.median(mm(sr,b))) for b in(0,1,2,3)},effects={},comparison=[],total=[])
        for k in('tsls','fixed','design'):
            E=[]
            for i in range(2):
                im=take(1)[:,0];as_=take(1)[:,0];s=take(4);tr=ex_['eff'][i]
                E.append(dict(imp_mean=float(im.mean()),imp_sd=float(im.std()),mean=float(as_.mean()),sd=float(as_.std()),med=float(np.median(as_)),cov={b:c95(as_,mm(s,b),tr) for b in SS},mean_ok=float(as_[ok].mean()),sd_ok=float(as_[ok].std()),cov_ok=c95(as_[ok],mm(s,3)[ok],tr)))
                if k=='tsls':
                    d=take(1)[:,0];s=take(4);rj=abs(d)>1.959964*s[:,2];e['comparison'].append(dict(delta=tr-(ex_['ati']-ex_['tau'][i]+tr),rej=float(rj.mean()),rej_ok=float(rj[ok].mean()) if ok.mean()>.5 else None,rej_max=float((abs(d)>1.959964*mm(s,3)).mean()),
                        rej_s={b:float((abs(d)>1.959964*s[:,b]).mean()) for b in SS},rej_ok_s={b:float((abs(d)>1.959964*s[:,b])[ok].mean()) if ok.mean()>.5 else None for b in SS}))
                    a=take(1)[:,0];s=take(4);tau=ex_['tau'][i];e['total'].append(dict(tau=tau,mean=float(a.mean()),med=float(np.median(a)),sd=float(a.std()),se=float(np.median(mm(s,3))),se0=float(np.median(s[:,0])),cov_tau={b:c95(a,mm(s,b),tau) for b in SS},cov_ate=c95(a,mm(s,3),ex_['ate']),cov_ate_max={b:c95(a,mm(s,b),ex_['ate']) for b in SS}))
            e['effects'][k]=E
            if k=='tsls':a=take(1)[:,0];s=take(4);e['implied_total']=dict(mean=float(a.mean()),med=float(np.median(a)),sd=float(a.std()),cov_ate=c95(a,mm(s,3),ex_['ate']),cov_ate_max={b:c95(a,mm(s,b),ex_['ate']) for b in SS},cov_ati=c95(a,mm(s,3),ex_['ati']))
        assert j==X.shape[1];res[key]=e;print(key,json.dumps(e),flush=True)
    json.dump(res,open(ROOT/f'results/mc5_{name}.json','w'),indent=1)
