"""Theorem 6: distribution of rho-hat, t, F and AR when treatment effects are n^(-1/2) times those of a misspecified model,
compared with draws from the stated limit. Output: results/check_theory4.txt"""
from models import *
P=.5;v=P*(1-P);CR=3.841459;out=[]
def pr(*a):s=' '.join(str(x) for x in a);print(s,flush=True);out.append(s)
def run(n,c,R,s):
    A=rgg(n,6,np.random.default_rng(5));S=Setup(A,7,True);W=S.W;I=sp.identity(S.n,format='csr');rng=np.random.default_rng(11);y0=S.y0
    T=(I+.5*W)*(c/n**.5);WT=W@T;r0=float(W.multiply(T).sum()/W.multiply(WT).sum());mu=v*float(W.multiply(WT).sum())/n**.5   # neighbours' treatments: the SAR model is wrong
    M=lambda x:x-x.mean();z=np.column_stack([W.T@M(y0-r0*(W@y0)),W.T@M(W@y0)]);Om=v*z.T@z/n
    B=ball(A,s) if s else I;F=(sp.diags(1/np.sqrt(np.asarray(B.sum(1)).ravel()))@B).tocsr();o=[]
    for _ in range(R):
        D=(rng.random(n)<P)*1.;Y=y0+T@D;py,pw=moments(Y,D,P,W,[I],[W]);q=np.column_stack([py,pw]);g=q.mean(0);f=F.T@q;V=f.T@f/n
        rh=g[0]/g[1];t2=n*(g[0]-r0*g[1])**2/(V[0,0]-2*rh*V[0,1]+rh**2*V[1,1]);ar=n*(g[0]-r0*g[1])**2/(V[0,0]-2*r0*V[0,1]+r0**2*V[1,1]);o.append([rh-r0,t2,n*g[1]**2/V[1,1],ar])
    o=np.array(o);x=rng.multivariate_normal([0,0],Om,400000);k=x[:,0]/(mu+x[:,1]);l=np.column_stack([k,x[:,0]**2/(Om[0,0]-2*k*Om[0,1]+k**2*Om[1,1]),(mu+x[:,1])**2/Om[1,1],x[:,0]**2/Om[0,0]])
    st=lambda a:[round(float(u),3) for u in(*np.quantile(a[:,0],[.1,.5,.9]),(a[:,1]>CR).mean(),np.median(a[:,2]),(a[:,2]>10).mean(),(a[:,3]>CR).mean())]
    pr('n',n,'effect scale',c,'kernel s',s,'mu^2/Omega22 %.2f'%(mu**2/Om[1,1]));pr('   simulated',st(o));pr('   limit    ',st(l))
pr('quantiles .1 .5 .9 of rho-hat minus r0; P(t^2>3.84); median F; P(F>10); P(AR>3.84)')
for n in(400,1600,6400):
    for c in(10,20,40):run(n,c,4000,0)
run(6400,20,4000,2)
open(ROOT/'results/check_theory4.txt','w').write('\n'.join(out)+'\n')
