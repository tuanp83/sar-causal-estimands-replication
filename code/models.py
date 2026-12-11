"""Outcome models of Section 7 and Appendix B. Each returns Y(D) given fixed baseline y0; own effects are 1, or k_i/mean(k) in model own."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from sarlib import *
def W2off(W):
    """W^2 with its diagonal set to zero."""
    B=(W@W).tocsr();return (B-sp.diags(B.diagonal())).tocsr()
class Setup:
    def __init__(s,A,seed,smooth):
        s.A=A;s.W=rownorm(A);s.n=A.shape[0];s.deg=np.asarray(A.sum(1)).ravel();rng=np.random.default_rng(seed)
        e=rng.normal(size=s.n)
        if smooth:e=splu(sp.csc_matrix(sp.identity(s.n)-.9*s.W)).solve(e)
        s.y0=(e-e.mean())/e.std();I=sp.identity(s.n)
        s.gi=s.deg/s.deg.mean();s.W20=W2off(s.W)
        s.bi=np.where(s.deg<=np.median(s.deg),.6,.2)
        s.lu={'sar':splu(sp.csc_matrix(I-.4*s.W)),'het':splu(sp.csc_matrix(I-sp.diags(s.bi)@s.W)),'sdm':splu(sp.csc_matrix(I-.3*s.W))}
    def Y(s,m,D):
        W,y0=s.W,s.y0
        if m=='none':return y0+D
        if m=='sar':return s.lu['sar'].solve(y0+D)
        if m=='own':return s.lu['sar'].solve(y0+s.gi*D)
        if m=='het':return s.lu['het'].solve(y0+D)
        if m=='sdm':return s.lu['sdm'].solve(y0+D+.3*(W@D))
        if m=='local':return y0+D+.5*(W@D)
        if m=='thres':return y0+D+1.*(W@D>=.5)
        if m=='nonl':
            y=y0+D
            for _ in range(60):
                z=y0+D+.8*np.tanh(W@y)
                if abs(z-y).max()<1e-10:break
                y=z
            return z
NAMES=dict(none='No spillovers',sar='SAR',own='SAR, unequal $g_i$',het='SAR, unequal $\\beta_i$',nonl='Nonlinear response',sdm='SDM',local='Neighbour treatment',thres='Threshold exposure')
def specs(S):
    W,I,W2=S.W,sp.identity(S.n,format='csr'),S.W20
    return dict(sarW=([I],[W]),sarA=([I],[S.A]),sarWW=([I],[W,W2]),sdm=([I,W],[W2]))
def Tmat(S,m):
    """Exact effect matrix T for p=1/2 (None for the nonlinear response model)."""
    from math import comb,ceil
    n=S.n;W=S.W.toarray();I=np.eye(n)
    if m=='none':return I
    if m=='sar':return S.lu['sar'].solve(I)
    if m=='own':return S.lu['sar'].solve(np.diag(S.gi))
    if m=='het':return S.lu['het'].solve(I)
    if m=='sdm':return S.lu['sdm'].solve(I+.3*W)
    if m=='local':return I+.5*W
    if m=='thres':
        g=np.array([comb(int(k)-1,ceil(k/2)-1)*.5**(k-1) for k in S.deg]);return I+g[:,None]*(W>0)
    return None
def solve(Q,G,g):
    Qi=np.linalg.inv(Q);return np.linalg.solve(G.T@Qi@G,G.T@Qi@g),Qi
def dots(S,k):
    C,H=specs(S)[k];return C,H,C+H
def exact(S,m):
    """theta* for each specification, ADE, ATE, ANE (effect of treating a unit and its neighbours)."""
    T=Tmat(S,m);n=S.n;WT=S.W@T;out={}
    dot=lambda a,B:float(a.multiply(B).sum())/n
    for k in specs(S):
        C,H,Am=dots(S,k);Q=np.array([[dot(a,b) for b in Am] for a in Am])
        G=np.column_stack([[dot(a,WT) for a in Am]]+[[dot(a,c) for a in Am] for c in C]);g=np.array([dot(a,T) for a in Am])
        if k=='sdm' and m=='none':continue     # <H,WT>=0: not identified
        out[k]=solve(Q,G,g)[0]
    return out,np.trace(T)/n,T.sum()/n,(np.trace(T)+dot(S.A,T)*n)/n
def simulated(S,m,p,R,seed):
    """The same quantities by averaging moments over R random assignments (nonlinear response model)."""
    rng=np.random.default_rng(seed);sp_=specs(S);acc={k:0 for k in sp_};n=S.n;W=S.W;v=p*(1-p);h=.02;ade=ate=ane=0
    for r in range(R):
        u=rng.random(n);D=(u<p)*1.;Y=S.Y(m,D);Dt=D-p;Yc=Y-Y.mean()
        ade+=Dt@Yc/(n*v)/R;ane+=(Dt+S.A@Dt)@Yc/(n*v)/R
        if r%4==0:ate+=(S.Y(m,(u<p+h)*1.)-S.Y(m,(u<p-h)*1.)).mean()/(2*h)/((R+3)//4)
        WY=W@Yc
        for k,(C,H) in sp_.items():
            Z=np.column_stack([a@Dt for a in C+H]);acc[k]=acc[k]+Z.T@np.column_stack([WY,Yc])/n/R/v
    out={}
    dot=lambda a,b:float(a.multiply(b).sum())/n
    for k in sp_:
        C,H,Am=dots(S,k);Q=np.array([[dot(a,b) for b in Am] for a in Am])
        G=np.column_stack([acc[k][:,0]]+[[dot(a,c) for a in Am] for c in C]);out[k]=solve(Q,G,acc[k][:,1])[0]
    return out,ade,ate,ane
def lesage(S,th):
    """Average direct and total effects implied by SAR (theta=(rho,beta)) or SDM (rho,beta,theta)."""
    n=S.n;I=sp.identity(n,format='csr');B=(th[1]*I+(th[2]*S.W if len(th)>2 else 0*S.W)).toarray()
    E=splu(sp.csc_matrix(I-th[0]*S.W)).solve(B);return np.trace(E)/n,E.sum()/n
