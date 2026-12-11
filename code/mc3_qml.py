"""Gaussian QML of the SAR model under the outcome models of Table 1 (county map, p=1/2): median over R assignments,
for a spatially correlated and for an independent baseline."""
import json
from models import *
from scipy.optimize import minimize_scalar
P=.5
def qml(Y,D,W,l):
    n=len(Y);X=np.c_[np.ones(n),D];Q,_=np.linalg.qr(X);f=lambda a:a-Q@(Q.T@a);a,b=f(Y),f(W@Y);aa,ab,bb=a@a,a@b,b@b
    g=lambda r:-np.log(1-r*l).sum()/n+.5*np.log((aa-2*r*ab+r*r*bb)/n);return minimize_scalar(g,bounds=(-.99,.999),method='bounded',options=dict(xatol=1e-7)).x
if __name__=='__main__':
    A=counties();l=Spectrum(A).l;res={}
    for sm in(True,False):
        S=Setup(A,7,sm);y=S.y0-S.y0.mean();I=y@(S.W@y)/(y@y);print('baseline Moran I',round(I,3));res[f'moran_{int(sm)}']=I
        for m in NAMES:
            rng=np.random.default_rng(11);r=[]
            for _ in range(200):D=(rng.random(S.n)<P)*1.;r.append(qml(S.Y(m,D),D,S.W,l))
            res[f'{m}_{int(sm)}']=dict(med=float(np.median(r)),sd=float(np.std(r)));print(sm,m,np.round(np.median(r),3),np.round(np.std(r),3))
    json.dump(res,open(ROOT/'results/mc3_qml.json','w'),indent=1)
