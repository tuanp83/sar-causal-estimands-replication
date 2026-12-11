"""Rejection rate of J (kernel with s from the rule of Section 5.3) when neighbours' treatments affect outcomes, Y = a + D + g WD, as a function of g."""
import json
from concurrent.futures import ProcessPoolExecutor
from models import *
P=.5;GR=(0,.25,.5,.75,1.,1.25)
def job(a):
    nm,sm,seed,R=a;import sys;sys.argv=['x',nm,'1'];from mc2_inference import jcue2,factors
    A=counties() if nm=='county' else rgg(int(nm[3:]),6,np.random.default_rng(5));S=Setup(A,7,sm);F=factors(A)[radius(A)];I=sp.identity(S.n,format='csr');H=[partial([I],h) for h in(S.W,S.W20)];rng=np.random.default_rng(seed);o=[]
    for _ in range(R):
        D=(rng.random(S.n)<P)*1.;o.append([jcue2(*moments(S.y0+D+g*(S.W@D),D,P,S.W,[I],H),F)>3.841459 for g in GR])
    return nm,sm,np.array(o)
if __name__=='__main__':
    r={}
    with ProcessPoolExecutor(10) as ex:
        for nm,sm,o in ex.map(job,[(nm,sm,8000+i,100) for nm in('rgg400','rgg1600','county') for sm in(False,True) for i in range(11)]):r.setdefault(f'{nm}|{"corr" if sm else "ind"}',[]).append(o)
    r={k:np.vstack(v).mean(0).round(4).tolist() for k,v in r.items()};r['grid']=list(GR);print(r);json.dump(r,open(ROOT/'results/mc4_power.json','w'))
