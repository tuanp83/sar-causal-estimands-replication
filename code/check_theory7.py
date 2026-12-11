"""Checks: the case of equality in Theorem 4(iv) (h_1=0), the lower bound on the norm of the overlap kernel used after
Proposition 4, and Proposition 5(iii) with coefficients that are fixed in advance.
Output: results/check_theory7.txt"""
import itertools
from models import *
out=[]
def say(*a):t=' '.join(str(x) for x in a);out.append(t);print(t,flush=True)
# equality in (8): cube, three neighbours, no triangles, g=1, gamma=0.5
V=np.array(list(itertools.product((0,1),repeat=3)));A=(abs(V[:,None]-V[None]).sum(2)==1)*1.;W=A/3;n=8;T=np.eye(n)+.5*W;ip=lambda a,b:(a*b).sum()/n
H=[np.eye(n),W];G=np.array([[ip(h,W@T),ip(h,H[0])] for h in H]);Q=np.array([[ip(a,b) for b in H] for a in H]);u=np.linalg.solve(G.T@np.linalg.solve(Q,G),[1,0]);h=np.linalg.solve(Q,G@u)
De=np.array(list(itertools.product((0,1),repeat=n)),float)-.5;R=T-.5*W@T-(1-.25/3)*np.eye(n);psi=4*De*((De@R.T)@(h[0]*H[0]+h[1]*W))
say('cube: h_1 = %.1e, n sigma^2 / sum E psi^2 = %.6f'%(h[0],psi.sum(1).var()/(psi**2).mean(0).sum()))
# overlap kernel on a random network with four neighbours, at radii beyond those at which the network is locally a tree
B=regular(3000,4,np.random.default_rng(5));E=B.nonzero()
for s in range(1,7):
    K=kernel(B,s);m=ball(B,s).sum()/3000;nm=sp.linalg.eigsh(K,1,return_eigenvectors=False)[0];say(f's={s}: mean neighbourhood {m:.1f} <= norm {nm:.1f} (n^(1/2) = {3000**.5:.1f}); mean overlap of neighbours {np.asarray(K[E]).mean():.3f}, tree {2*(3**s-1)/(4*3**s-2):.3f}');assert nm>=m-1e-6
for nm_,A_ in(('geometric, n=400',rgg(400,6,np.random.default_rng(5))),('contiguity',counties())):
    for s in(1,2,3):m=ball(A_,s).sum()/A_.shape[0];x=sp.linalg.eigsh(kernel(A_,s),1,return_eigenvectors=False)[0];say(f'{nm_}, s={s}: mean neighbourhood {m:.1f} <= norm {x:.1f}');assert x>=m-1e-6
# corrected total effect with fixed coefficients (rho,beta)=(0.3,1): centre ATE-E_s(theta0), interval from phi_j only
P=.5;v=.25
for nn in(400,1600):
    S=Setup(rgg(nn,6,np.random.default_rng(5)),7,False);W=S.W;n=nn;T=np.eye(n)+.5*W.toarray();T0=np.linalg.inv(np.eye(n)-.3*W.toarray());F=kernel(S.A,radius(S.A));rg=np.random.default_rng(11)
    for s in(1,2):
        M=ball(S.A,s);far=1-M.toarray();Es=((T-T0)*far).sum()/n;tau=T.sum()/n-Es;x=[]
        for _ in range(4000):
            Dt=(rg.random(n)<P)-P;Y=S.y0+T@(Dt+P);u=Y-T0@Dt;u=u-u.mean();ph=Dt/v*(M.T@u);x.append((T0.sum()/n+ph.mean(),max(ph@ph,ph@(F@ph))**.5/n))
        x=np.array(x);say(f'fixed coefficients, n={n}, s={s}: ATE {T.sum()/n:.3f}, E_s(theta0) {Es:.3f}, tau_s(theta0) {tau:.3f}, mean of the estimator {x[:,0].mean():.3f} (simulation s.e. {x[:,0].std()/4000**.5:.3f}), coverage of tau_s(theta0) {100*(abs(x[:,0]-tau)<=1.959964*x[:,1]).mean():.1f}')
(ROOT/'results/check_theory7.txt').write_text('\n'.join(out)+'\n')
