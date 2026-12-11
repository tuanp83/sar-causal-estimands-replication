"""Checks with unequal treatment probabilities and instruments H_l V^-1 (D-p): the estimand, Theorems 1 and 2, the variance identity in
Theorem 4(iv) with its case of equality, the kernels in Proposition 4, the bounds (5) and the representation in Proposition 5.
Output: results/check_theory6.txt"""
import itertools
from models import *
out=[]
def say(*a):t=' '.join(str(x) for x in a);out.append(t);print(t,flush=True)
br=lambda a,b:float((a*b).sum());rng=np.random.default_rng(3)
# small irregular network, all assignments
n=9;A=np.zeros((n,n))
for i,j in((0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,0),(0,4),(2,6),(1,5),(1,7)):A[i,j]=A[j,i]=1
k=A.sum(1);W=A/k[:,None];I=np.eye(n);W2=W@W;W2-=np.diag(np.diag(W2));p=rng.uniform(.2,.8,n);v=p*(1-p)
D=np.array(list(itertools.product((0,1),repeat=n)),float);pr=np.prod(np.where(D==1,p,1-p),1);Dt=D-p;Dc=Dt/v
def solve_y(f):
    Y=np.zeros_like(D)
    for _ in range(200):Y=f(Y@W.T,D)
    return Y
a=rng.normal(size=n);b=rng.uniform(0,.7,n);g=rng.uniform(.5,1.5,n);ga=rng.uniform(0,.5,n)
cases=dict(nonlinear=solve_y(lambda l,d:a+.7*np.tanh(l+.5*d)+g*d),linear=solve_y(lambda l,d:a+b*l+g*d+ga*(d@W.T)))
Emat=lambda Y:np.array([[float(pr@(Dc[:,j]*Y[:,i])) for j in range(n)] for i in range(n)])        # E[Dc_j Y_i]
def Tdef(Y):
    """Average effect of switching treatment j, from the definition."""
    T=np.zeros((n,n));w=2**np.arange(n)[::-1];ix=(D@w).astype(int)
    for j in range(n):hi=ix|int(w[j]);lo=ix&~int(w[j]);T[:,j]=pr@(Y[hi]-Y[lo])
    return T
def est(T,B,H):
    Am=B+H;WT=W@T;G=np.array([[br(h,WT)]+[br(h,c) for c in B] for h in Am])/n;Q=np.array([[br(h/v,m) for m in Am] for h in Am])/n;g0=np.array([br(h,T) for h in Am])/n
    Qi=np.linalg.inv(Q);L=np.linalg.solve(G.T@Qi@G,G.T@Qi);return L@g0,sum(c*h for c,h in zip(L[0],Am)),L,Q
for nm,Y in cases.items():
    T=Tdef(Y);say(nm,'E[Dc_j Y_i]=T: %.1e'%abs(T-Emat(Y)).max())
    for s,B,H in(('SAR',[I],[W]),('SAR two instruments',[I],[W,W2]),('SDM',[I,W],[W2])):
        th,Ht,L,Q=est(T,B,H)
        # population 2SLS from cross moments computed by enumeration
        Z=[Dc@h.T for h in B+H];X=[Y@W.T]+[Dt@c.T for c in B];m=lambda a_,b_:float(pr@((a_*b_).sum(1)))/n;EY=pr@Y
        Gm=np.array([[m(z,x-pr@x) for x in X] for z in Z]);Qm=np.array([[m(z,y) for y in Z] for z in Z]);gm=np.array([m(z,Y-EY) for z in Z]);Qi=np.linalg.inv(Qm);t2=np.linalg.solve(Gm.T@Qi@Gm,Gm.T@Qi@gm)
        say(' ',s,'estimand',np.round(th,4),'from cross moments: %.1e'%abs(th-t2).max(),'Prop 1 ratio: %.1e'%abs(th[0]-br(Ht,T)/br(Ht,W@T)),'[Ht,B]: %.1e'%max(abs(br(Ht,c)) for c in B))
        if nm=='linear':om=(Ht*(W@T)).sum(1);say('    Theorem 1(iii): %.1e'%abs(th[0]-(om@b+ga@(Ht*W).sum(1))/om.sum()))
        if len(H)==1:
            S=np.linalg.inv(I-th[0]*W);Ts=S@sum(c*x for c,x in zip(th[1:],B));R=T-th[0]*W@T-sum(c*x for c,x in zip(th[1:],B));F=np.array([x.ravel() for x in B+H]).T
            for lab,M in(('M=I',I),('M=I+A',I+A),("M=11'",np.ones((n,n)))):
                x=(S.T@M).ravel();Xi=(x-F@np.linalg.lstsq(F,x,rcond=None)[0]).reshape(n,n);d=br(M,T-Ts);dg=np.diag(np.diag(Xi));Rd=np.diag(np.diag(R));fn=np.linalg.norm
                bd=fn(dg)*fn(Rd)+fn(Xi-dg)*fn(R-Rd);say('    Theorem 2(ii)',lab,'difference %.5f identity %.1e bound (4) %.5f'%(d/n,abs(d-br(Xi,R)),bd/n));assert abs(d)<=bd+1e-9
# variance identity (8), unequal probabilities
Y=cases['linear'];T=Tdef(Y);th,Ht,L,Q=est(T,[I],[W])
for row,lab in((0,'rho'),(1,'beta')):
    Nh=L[row,0]*I+L[row,1]*W;e=Y-pr@Y+0*Y;E=Y-th[0]*Y@W.T-th[1]*Dt;E=E-(pr@E).mean();psi=Dc*(E@Nh);Vn=float(pr@(psi.sum(1)-pr@psi.sum(1))**2);R=T-th[0]*W@T-th[1]*I;Ph=Nh.T@R;e2=pr@psi**2
    f=e2.sum()+(Ph*Ph.T).sum()-2*(np.diag(Ph)**2).sum();say('Theorem 4(iv)',lab,'n sigma^2 %.5f identity %.1e ratio to sum E psi^2 %.3f'%(Vn,abs(Vn-f),Vn/e2.sum()),'E psi_j=(N_h\'R)_jj: %.1e'%abs(pr@psi-np.diag(Ph)).max())
m=10;C=np.zeros((m,m));i=np.arange(m);C[i,(i+1)%m]=C[(i+1)%m,i]=1;Wc=C/2;De=np.array(list(itertools.product((0,1),repeat=m)),float)-.5;Tc=np.eye(m)+.5*Wc;r=.5;be=1-.25/2
E=De@(Tc-r*Wc@Tc-be*np.eye(m)).T;psi=4*De*(E@Wc);say('equality: cycle of 10 units, g=1, gamma=0.5: n sigma^2 / sum E psi^2 = %.6f'%(psi.sum(1).var()/(psi**2).mean(0).sum()))
# kernels
for kk in(3,4,5):
    G=regular(4000,kk,np.random.default_rng(1));E=G.nonzero()
    for s in(1,2):
        K=kernel(G,s);x=np.asarray(K[E]).ravel();f=2*((kk-1)**s-1)/(kk*(kk-1)**s-2);say(f'tree value of the overlap kernel, {kk} neighbours, s={s}: formula {f:.4f}, median over pairs {np.median(x):.4f}')
G=regular(400,4,np.random.default_rng(2));g1=ball(G,2).toarray();F=positive(G,2);l=np.linalg.eigvalsh(F@F.T-g1);say('G+ - G positive semidefinite: smallest eigenvalue %.1e'%l.min(),'norm %.3f, largest neighbourhood %d'%(np.linalg.norm(F@F.T,2),g1.sum(1).max()))
# bounds (5) on the contiguity network
Ac=counties();Wc=rownorm(Ac).toarray();n=Wc.shape[0];In=np.eye(n);nw=np.linalg.norm(Wc,2);fr=lambda x:(x**2).sum()**.5/n**.5
for r in(.1,.25,.5,.8):
    S=np.linalg.inv(In-r*Wc);X=S.T;X=X-np.trace(X)/n*In-br(X,Wc)/br(Wc,Wc)*Wc;d=np.diag(np.diag(X));b2=r*r*nw**2*np.linalg.norm(S,2);say(f'bounds (5), rho={r}: {fr(d):.4f} <= {b2:.4f}, {fr(X-d):.4f} <= {r*nw+b2:.4f}');assert fr(d)<=b2 and fr(X-d)<=r*nw+b2
say('spectral norm of W %.3f'%nw)
# Proposition 5: linear representation with unequal probabilities
for nn in(400,1600):
    A=rgg(nn,6,np.random.default_rng(5));W=rownorm(A).tocsr();n=nn;rg=np.random.default_rng(8);p=rg.uniform(.25,.75,n);v=p*(1-p);a=rg.normal(size=n);bi=rg.uniform(.1,.6,n);gi=rg.uniform(.5,1.5,n);Wd=W.toarray();I=np.eye(n)
    S1=np.linalg.inv(I-np.diag(bi)@Wd);T=S1@np.diag(gi);mu=S1@a;r=br(Wd,T)/br(Wd,Wd@T);be=np.trace(T-r*Wd@T)/n;S=np.linalg.inv(I-r*Wd);Ts=be*S;EY=mu+T@p
    lu=splu(sp.csc_matrix(sp.identity(n)-r*W));WT=br(Wd,Wd@T)/n;c01=np.trace(Wd@T)/n;M1=ball(A,1);Mn=(sp.identity(n)+A).tocsr();J=np.ones((n,n));SWT=S@Wd@Ts
    def rep(M,N,e,Dc):
        ph=Dc*(M.T@(lu.solve(e)));ph0=Dc*(W.T@e)/WT;ph1=Dc*e-c01*ph0;return (ph+br(N,SWT)/n*ph0+br(N,S)/n*ph1).sum()
    res=[]
    for _ in range(400):
        D=(rg.random(n)<p)*1.;Dt=D-p;Dc=Dt/v;Y=mu+T@D;WY=W@Y;z=W@Dc;X=np.column_stack([np.ones(n),WY,Dt]);Z=np.column_stack([np.ones(n),z,Dc]);t=np.linalg.solve(Z.T@X,Z.T@Y);rh,bh=t[1:]
        # 2SLS equals the ratio of moments at any r0
        q=lambda y:y-X[:,[0,2]]@np.linalg.solve(Z[:,[0,2]].T@X[:,[0,2]],Z[:,[0,2]].T@y);id_=abs(rh-.2-(z@q(Y-.2*WY))/(z@q(WY)))
        u=splu(sp.csc_matrix(sp.identity(n)-rh*W)).solve(Y-rh*WY-bh*Dt);u=u-u.mean();e=Y-r*WY-be*Dt;e=e-(EY-r*(W@EY)).mean()
        dM=(Mn@Dc)@u/n;tot=bh/(1-rh)+(M1@Dc)@u/n;res.append([dM-br(Mn.toarray(),T-Ts)/n,rep(Mn,-Mn.toarray(),e,Dc)/n,tot-(Ts.sum()+br(M1.toarray(),T-Ts))/n,rep(M1,J-M1.toarray(),e,Dc)/n,id_])
    x=np.array(res);x[:,1]-=np.mean(x[:,1])-np.mean(x[:,0]);c=lambda a_,b_:(np.corrcoef(a_,b_)[0,1],a_.std()*n**.5,b_.std()*n**.5)
    say(f'Proposition 5, unequal probabilities, n={n}: Delta_M correlation %.4f, sqrt(n) s.d. %.3f and %.3f;'%c(x[:,0],x[:,1]),'tau_1 correlation %.4f, sqrt(n) s.d. %.3f and %.3f;'%c(x[:,2],x[:,3]),'mean errors %.4f %.4f'%(x[:,0].mean(),x[:,2].mean()),'2SLS ratio: %.1e'%x[:,4].max())
(ROOT/'results/check_theory6.txt').write_text('\n'.join(out)+'\n')
