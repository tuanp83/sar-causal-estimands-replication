"""Numbers, tables and the figure of the paper, from the json files in results."""
import json
from models import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
O=ROOT/'output';J=lambda f:json.load(open(ROOT/f'results/{f}.json'))
R=J('mc1_estimands');Q=J('mc3_qml');M={k:J('mc2_'+k) for k in('rgg400','rgg1600','county')};M5={k:J('mc5_'+k) for k in M};M6={k:J('mc6_'+k) for k in(*M,'reg3000')}
L=dict(none='No spillovers',sar='SAR',own=r'Unequal $g_i$',het=r'Unequal $\beta_i$',nonl='Nonlinear response',sdm='SDM',local="Neighbours' treatments",thres='Threshold')
PN=dict(rgg400='$n=400$',rgg1600='$n=1{,}600$',county='Contiguity network')
f2=lambda x:(f'{x:.2f}' if abs(x)>.005 else '0.00').replace('-','$-$');pc=lambda x:f'{100*x:.1f}';f3s=lambda x:(f'{x:.3f}' if abs(x)>=.0005 else '0.000').replace('-','$-$')
N={};res=R
N['NownATI'],N['NownATE']=f2(res['own']['spec']['sarW']['lp'][1]),f2(res['own']['ate'])
# estimands
X=J('exact_effects');l=[];lD=[];dash='---'
for m in L:
    r=res[m];s=r['spec'];x=X.get(m);ok=x is not None and m!='thres'
    lD.append(L[m]+'&'+'&'.join([f2(s['sarW']['th'][0]),f3s(s['sarW']['lp'][0]-r['ade']),f3s(x['bound_direct']) if x else dash,f2(r['ate']),f2(s['sarW']['lp'][1])]+([f2(x['total_K'][1]),f2(x['total_K'][2])] if ok else [dash]*2))+r'\\')
    c=[f2(r['ade']),f2(r['ate']),f2(s['sarW']['th'][0]),f2(s['sarW']['lp'][1]),f2(s['sarA']['th'][0]),f2(s['sarA']['lp'][1])]
    c+=[f2(s['sdm']['th'][0]),f2(s['sdm']['lp'][1])] if 'sdm' in s else [dash,dash]
    c+=[f2(Q[f'{m}_1']['med'])];l.append(L[m]+'&'+'&'.join(c)+r'\\')
(O/'tab_est.tex').write_text('\n'.join(l));(O/'tab_diff.tex').write_text('\n'.join(lD))
h=R['het_info'];t=res['thres']['spec'];e=res['het']
N.update(Nhetmean=f2(h['mean']),Nhetshare=f2(h['share']['rho']),Nhetnumber=f2(h['number']['rho']),Nmoran=f2(Q['moran_1']),Nhetcorrshare=f2(h['share']['corr_deg']),Nhetcorrnumber=f2(h['number']['corr_deg']),
 Nqmlmin=f2(min(Q[f'{m}_1']['med'] for m in L)),Nqmlmax=f2(max(Q[f'{m}_1']['med'] for m in L)),Npairs='9{,}063',Nrep='2{,}200',
 Nnegshare=pc(X['het']['sdm_neg_share']),Nnegmass=pc(X['het']['sdm_neg_mass']),NtotlocalA=f2(X['local']['total_K'][1]),NtotlocalB=f2(X['local']['total_K'][2]),
 Nadimax='%.3f'%max(abs(res[m]['spec']['sarW']['lp'][0]-res[m]['ade']) for m in L if abs(res[m]['spec']['sarW']['th'][0])<1))
def closed(m,k):x=X[m];return (x['ati']-x['total_K'][k])/(x['ati']-x['ate'])
for m in('local','sdm','het'):
    for k,w in((1,'one'),(2,'two')):N['Nclosed'+m+w]=f'{100*closed(m,k):.0f}'
assert N['Nclosedlocalone']==N['Nclosedsdmone']
bd={m:X[m]['bound_direct'] for m in('own','het','sdm','local')};N['Nboundmax'],N['Nboundown'],N['Ndiffown']=f3s(max(bd.values())),'%.4f'%bd['own'],'%.4f'%X['own']['diff_direct'];N['Nxid'],N['Nxio']='%.3f'%X['xi_half'][0],'%.3f'%X['xi_half'][1]
print('bound/difference',{m:round(bd[m]/X[m]['diff_direct'],2) for m in bd})
N['Nxidd'],N['Nxiod']=['%.2f'%v for v in X['xi_half_derivative']];N['Nxidse'],N['Nxiose']=['%.3f'%(.06*v) for v in X['xi_half_derivative']]
# kernels: spectral norms, mean value between neighbours, diagonal of the positive part
GN=dict(rgg400='Geometric, $n=400$',rgg1600='Geometric, $n=1{,}600$',county='Contiguity, $n=3{,}103$',reg3000='Random, $n=3{,}000$');nn=dict(rgg400=400,rgg1600=1600,county=3103,reg3000=3000)
to6=lambda v:'%s to %s'%(pc(min(v)),pc(max(v)));kn={g:M6[g]['kernels'] for g in GN};sb={g:max([s for s in(1,2,3) if kn[g][str(s)]['norm']<=nn[g]**.4],default=1) for g in GN};print('rule',sb);assert list(sb.values())==[1,1,2,2];rule=[sb[g] for g in('rgg400','rgg1600','county')]
(O/'tab_kern.tex').write_text('\n'.join(GN[g]+'&'+'&'.join(['%.1f'%k[str(s)]['ball'] for s in(1,2,3)]+['%.1f'%k[str(s)]['norm'] for s in(1,2,3)]+['%.1f'%(nn[g]**.4),str(sb[g])]+[f2(k[str(s)]['nbr']) for s in(1,2,3)]+[f2(k[str(s)]['pos_diag']) for s in(1,2)])+r'\\' for g,k in kn.items()))
nb=[f2(kn[g]['2']['nbr']) for g in('rgg400','rgg1600','county')];N['Nnbrtwo']=f'{nb[0]}, {nb[1]} and {nb[2]}';N['Nnbrreg']=f2(kn['reg3000']['2']['nbr'])
for s,a in(('1','one'),('2','two')):v=[100*(k[s]['pos_diag']**.5-1) for k in kn.values()];N['Nposlen'+a]='%.0f to %.0f'%(min(v),max(v))
l=[];C6=lambda e,k:pc(e[k]['cov']);L6=lambda e,k:'%.2f'%(e[k]['len']/e['V0']['len'])
for g,a in(('reg3000','Random network, each unit has four neighbours'),('county','Contiguity network')):
    l.append((r'\addlinespace ' if l else '')+r'\multicolumn{10}{@{}l}{\emph{'+a+r'}}\\')
    for b,t in(('const','equal'),('low','s.d. 0.25'),('iid','s.d. 1')):
        for m in(('sdm','local','thres','nonl') if b=='const' else ('local','thres','nonl')):
            e=M6[g][b+'|'+m];l.append(L[m]+'&'+t+'&'+'&'.join([C6(e,k) for k in('V0','max2','P1','P2','twoV0')]+[L6(e,k) for k in('max2','P1','P2')])+r'\\')
(O/'tab_reg.tex').write_text('\n'.join(l))
M7={g:J('mc7_'+g) for g in('reg3000','county')}
for g,a in(('reg3000','reg'),('county','cty')):
    for i,w in((2,'two'),(4,'four')):N['Nshr'+a+w]='%.0f'%(100*M7[g]['share'][i])
    e=M6[g];N['Nnl'+a+'max'],N['Nnl'+a+'pos'],N['Nnl'+a+'sd']=pc(e['const|nonl']['max2']['cov']),pc(e['const|nonl']['P2']['cov']),'%.3f'%e['const|nonl']['sd']
    cm=[m for m in('sdm','local','thres')];N['Nov'+a],N['Npo'+a],N['Ndb'+a]=[to6([e['const|'+m][k]['cov'] for m in cm]) for k in('max2','P2','twoV0')]
    v=[e[k]['exact'] for k in('const|sdm','const|local')];N['Nvr'+a]=' and '.join('%.2f'%(x['K2']/x['var']) for x in v);N['Nvn'+a]=' and '.join('%.2f'%(x['V0']/x['var']) for x in v)
def dsb(ms):return max(abs(round(100*e[w]['3'],1)-round(100*e[w][str(b)],1)) for g,b in zip(('rgg400','rgg1600','county'),rule) for k in('iid','smooth') for m in ms for w in('wald','ar') for e in[M5[g][k+'|'+m]])
# all tables use the radius sb[g] given by the rule; mx: results with the maximum over s<=sb[g]
mx=lambda g,e:e['max'][str(sb[g])];sg=lambda g:str(sb[g])
N['Nsbarchange'],N['Nsbarthres']='%.1f'%dsb([m for m in L if m!='thres']),'%.1f'%dsb(['thres'])
# coverage and instrument strength
key=lambda m,c:('smooth' if c else 'iid')+'|'+m
ln=lambda v:r'$\infty$' if v==np.inf else (f'{v:.2f}' if v<100 else '>100')
l=[];l2=[];l3=[]
for g,D in M.items():
    hd=lambda l,k:l.append((r'\addlinespace ' if l else '')+r'\multicolumn{%d}{@{}l}{\emph{'%k+PN[g]+r'}}\\')
    hd(l,13);hd(l2,11)
    for m in L:
        c=[];c2=[]
        for k in(0,1):
            e=D[key(m,k)];c+=[pc(e['cov'][i]) for i in(0,1,2)]+[pc(mx(g,e)['wald']),pc(e['ar'][0]),pc(mx(g,e)['ar'])]
            c2+=[f"{e['F'][0]:.1f}",f"{100*e['Flow']:.0f}",ln(mx(g,e)['wlen']),ln(mx(g,e)['arlen']),pc(1-mx(g,e)['bounded'])]
        l.append(L[m]+'&'+'&'.join(c)+r'\\');l2.append(L[m]+'&'+'&'.join(c2)+r'\\')
(O/'tab_cov.tex').write_text('\n'.join(l));(O/'tab_weak.tex').write_text('\n'.join(l2))
rng=lambda v:(pc(min(v)),pc(max(v)));S=lambda g,k:[M[g][key(m,k)] for m in L];to=lambda v:'%s to %s'%rng(v)
N['NcovARmin'],N['NcovARmax']=rng([mx(g,s)['ar'] for g in M for k in(0,1) for s in S(g,k)])
N['Nconvmin'],N['Nconvmax']=rng([s['cov'][i] for g in M for s in S(g,1) for i in(0,1)])
N['Nindmin'],N['Nindmax']=rng([c for g in M for s in S(g,0) for c in(*s['cov'][:3],mx(g,s)['wald'])])
for g,a in(('county','Nshockcounty'),('rgg1600','Nshockmid'),('rgg400','Nshocksmall')):N[a]=to([mx(g,s)['wald'] for s in S(g,1)])
N['Nshocksmallnt']=to([mx('rgg400',M['rgg400'][key(m,1)])['wald'] for m in L if m!='thres'])
N['Nkmax'],N['Nksmax']=[pc(mx(g,M[g][key('thres',1)])['ar']) for g in('county','rgg400')]
N['Nkmaxthree'],N['Nksmaxthree']=[pc(M[g][key('thres',1)]['max']['3']['ar']) for g in('county','rgg400')]
for i,a in enumerate(('zero','one','two','three')):
    N['Nk'+a]=pc(M['county'][key('thres',1)]['ar'][i]);N['Nks'+a]=pc(M['rgg400'][key('thres',1)]['ar'][i])
nt=[m for m in L if m!='thres'];md=lambda g,k,ms=nt:[M[g][key(m,k)]['F'][0] for m in ms];fr=lambda v:'%.0f to %.0f'%(min(v),max(v))
N['NFcountyind'],N['NFcountycorr']=fr(md('county',0)),fr(md('county',1));v=md('rgg400',1);N['NFsmallcorr']='%.1f to %.1f'%(min(v),max(v))
N['NFmidcorr']=fr(md('rgg1600',1));N['NFsmallind']=fr(md('rgg400',0));N['NFthressmall']='%.1f'%M['rgg400'][key('thres',1)]['F'][0];N['NFthrescounty']='%.0f'%M['county'][key('thres',1)]['F'][0]
v=[1-mx('rgg400',M['rgg400'][key(m,1)])['bounded'] for m in nt];N['Nunbsmall']='%.0f to %.0f'%(100*min(v),100*max(v));v=[1-M['rgg400'][key(m,1)]['bounded'][0] for m in nt];N['Nunbsmallzero']='%.0f to %.0f'%(100*min(v),100*max(v))
v=[1-mx(g,M[g][key(m,k)])['bounded'] for g in M for k in(0,1) for m in L if not(g=='rgg400' and k)];N['Nunbothermax']=pc(max(v))
# ratio of the length of the interval with the maximum over kernels to the one with s=0; length of AR relative to Wald, contiguity
v=[mx(g,s)['wlen']/s['wlen'][2] for g in M for k in(0,1) for s in S(g,k)];N['Nmaxlen']='%.0f to %.0f'%(100*min(v)-100,100*max(v)-100)
v=[[round(mx('county',s)['arlen'],2)/round(mx('county',s)['wlen'],2) for s in S('county',k)] for k in(0,1)];N['NARwald']='%.0f'%(100*max(v[1])-100);N['NARwaldind']='%.0f'%(100*max(v[0])-100);print('AR/Wald',[(min(x),max(x)) for x in v])
# tests
def rej(g,m,k,w):
    e=M[g][key(m,k)]
    if w=='J':return pc(e['J'][sb[g]])
    e=M5[g][key(m,k)]
    return pc(e['trimmed'] if w=='O' else e['comparison'][0]['rej_s'][sg(g)])
l=[L[m]+'&'+'&'.join(rej(g,m,k,w) for w,kk in(('J',(0,1)),('I',(0,1)),('O',(1,))) for g in PN for k in kk)+r'\\' for m in L];(O/'tab_test.tex').write_text('\n'.join(l))
N['NJsizemin'],N['NJsizemax']=rng([M[g][key(m,k)]['J'][sb[g]] for g in M for m in('none','sar','own') for k in(0,1)]);cr=lambda g,m,k:M5[g][key(m,k)]['comparison'][0]['rej_s'][sg(g)];N['NIsizemin'],N['NIsizemax']=rng([cr(g,m,k) for g in M for m in('none','sar') for k in(0,1)])
big=('rgg1600','county');jr=lambda ms,gs:to([M[g][key(m,k)]['J'][sb[g]] for g in gs for m in ms for k in(0,1)]);ir=lambda m,gs,ks:to([cr(g,m,k) for g in gs for k in ks])
N['NJthres']=rng([M[g][key('thres',k)]['J'][sb[g]] for g in big for k in(0,1)])[0];N['NJcontsmall'],N['NJcontbig'],N['NJhet']=jr(('sdm','local'),('rgg400',)),jr(('sdm','local'),big),jr(('het',),M)
N['NIhetind'],N['NIhetcorr'],N['NIhetsmall'],N['NIown']=ir('het',big,(0,)),ir('het',big,(1,)),ir('het',('rgg400',),(0,1)),pc(cr('county','own',0))
N['Ndeltaown'],N['Ndeltahet']='%.2f'%X['own']['delta_nb'],f2(X['het']['delta_nb'])
om=lambda gs,ks,ms:[M5[g][key(m,k)]['trimmed'] for g in gs for k in ks for m in ms];N['Nselsize']='%.1f'%max(abs(round(100*c['rej_s'][sg(g)],1)-round(100*c['rej_ok_s'][sg(g)],1)) for g in M for k in(0,1) for m in nt for c in[M5[g][key(m,k)]['comparison'][0]])
N['Nomsmall']=to(om(('rgg400',),(1,),nt));N['Nomrest']=pc(max(om(big,(0,1),nt)+om(('rgg400',),(0,),nt)));N['Nomind']=pc(max(om(M,(0,),nt)));N['Nomthres']=to(om(M,(0,1),('thres',)))
# estimates of effects: all samples, rho trimmed
l=[];f3=lambda x:f'{x:.2f}';sd3=lambda x:f'{x:.3f}' if x<10 else f'{x:.1f}';E5=lambda g,m,k,w:M5[g][key(m,k)]['effects'][w][0]
for g in('county','rgg400'):
    l.append((r'\addlinespace ' if l else '')+r'\multicolumn{18}{@{}l}{\emph{'+PN[g]+r'}}\\')
    for m in nt:
        tr=[M5[g][key(m,k)]['eff'][0] for k in(0,1)];c=[f3(tr[0]) if m!='nonl' else f3(tr[0])+'/'+f3(tr[1])]
        for k in(0,1):
            d,t,x=[E5(g,m,k,w) for w in('design','tsls','fixed')];c+=[sd3(d['sd']),f3(t['imp_mean']),sd3(t['imp_sd']),f3(t['mean']),sd3(t['sd']),pc(t['cov'][sg(g)]),sd3(x['sd']),pc(x['cov'][sg(g)])]
        l.append(L[m]+'&'+'&'.join(c)+r'\\')
(O/'tab_assist.tex').write_text('\n'.join(l))
rd=lambda x:float(sd3(x));red=lambda g,k,w:[100*(1-rd(E5(g,m,k,w)['sd'])/rd(E5(g,m,k,'design')['sd'])) for m in nt];ft=lambda v:'%.0f to %.0f'%(min(v),max(v))
N['Nsaveind'],N['Nsavecorr'],N['Nfixgain']=ft(red('county',0,'tsls')),ft(red('county',1,'tsls')),ft(red('rgg400',1,'fixed'))
print('reductions',red('county',0,'tsls'),red('county',1,'tsls'),red('rgg400',1,'fixed'));print('fixed relative to 2SLS s.d., contiguity',[round(E5('county',m,k,'fixed')['sd']/E5('county',m,k,'tsls')['sd'],3) for k in(0,1) for m in nt])
N['Nfixbias']='%.2f'%max(abs(E5(g,m,k,w)['mean']-M5[g][key(m,k)]['eff'][0]) for g in('county','rgg400') for k in(0,1) for m in nt for w in('design','fixed'))
N['Nasscov']=to([E5(g,m,k,'tsls')['cov'][sg(g)] for g in big for k in(0,1) for m in nt])
w=[E5('rgg400',m,1,'tsls') for m in nt];N['Nimpweak']='%.2f to %.2f'%(min(x['imp_mean'] for x in w),max(x['imp_mean'] for x in w));N['Nimpweaksd']='%.1f'%max(x['imp_sd'] for x in w);N['Nfixcovweak']=to([E5('rgg400',m,1,'fixed')['cov'][sg('rgg400')] for m in nt])
e=E5('county','het',0,'tsls');N['Nimphet'],N['Ntruehet']=f3(e['imp_mean']),f3(M5['county'][key('het',0)]['eff'][0])
e=[E5('rgg400','none',1,w) for w in('tsls','design','fixed')];N['Nselass'],N['Nseldes']=f3(e[0]['mean']),f3(e[1]['mean']);N['Nselassok'],N['Nseldesok'],N['Nselfixok']=[f3(x['mean_ok']) for x in e]
# total effects, contiguity network
cb=sg('county')
l=[];T5=lambda g,m,k:M5[g][key(m,k)]
for k,a in((0,'Independent $a_i$'),(1,'Spatially correlated $a_i$')):
    l.append((r'\addlinespace ' if l else '')+r'\multicolumn{16}{@{}l}{\emph{'+a+r'}}\\')
    for m in nt:
        e=T5('county',m,k);i=e['implied_total'];c=[f3(e['ate']),f3(e['ati'])]+[f3(t['tau']) for t in e['total']]+[f3(i['mean']),f3(i['sd']),pc(i['cov_ate_max'][cb])]
        for t in e['total']:c+=[f3(t['mean']),f3(t['sd']),pc(t['cov_tau'][cb]),pc(t['cov_ate_max'][cb])]
        l.append(L[m]+'&'+'&'.join(c)+r'\\')
(O/'tab_total.tex').write_text('\n'.join(l))
N['Ntotcov']=to([t['cov_tau'][cb] for k in(0,1) for m in nt for t in T5('county',m,k)['total']]);N['Nimpcovmin']=pc(min(T5('county',m,k)['implied_total']['cov_ate_max'][cb] for k in(0,1) for m in nt))
N['Ntotonemin'],N['Ntottwomin']=[pc(min(T5('county',m,k)['total'][i]['cov_ate_max'][cb] for k in(0,1) for m in nt)) for i in(0,1)]
e=T5('county','local',0);N['Nimpcovlocal'],N['Ntotonelocal'],N['Ntottwolocal']=pc(e['implied_total']['cov_ate_max'][cb]),pc(e['total'][0]['cov_ate_max'][cb]),pc(e['total'][1]['cov_ate_max'][cb])
for k,a in((0,'Ntotsdind'),(1,'Ntotsdcorr')):v=[round(T5('county',m,k)['total'][1]['sd'],2)/round(T5('county',m,k)['implied_total']['sd'],2) for m in nt];N[a]='%.1f to %.1f'%(min(v),max(v))
N['Ntotweak']='%.1f'%max(T5('rgg400',m,1)['total'][0]['sd'] for m in nt)
d1=lambda a,b:abs(round(100*a,1)-round(100*b,1))     # sensitivity of Tables 7 and 8 to the radius 3
N['Nsbareff']='%.1f'%max([d1(E5(g,m,k,w)['cov']['3'],E5(g,m,k,w)['cov'][sg(g)]) for g in('county','rgg400') for m in nt for k in(0,1) for w in('tsls','fixed')]+[d1(t[c]['3'],t[c][cb]) for m in nt for k in(0,1) for t in T5('county',m,k)['total'] for c in('cov_tau','cov_ate_max')]+[d1(x['3'],x[cb]) for m in nt for k in(0,1) for x in[T5('county',m,k)['implied_total']['cov_ate_max']]])
for g in M:print(g,'total cov tau',to([t['cov_tau'][sg(g)] for k in(0,1) for m in nt for t in T5(g,m,k)['total']]))
# power of J
W4=J('mc4_power');l=[]
for g in PN:
    for k,a in(('ind','independent'),('corr','correlated')):l.append(PN[g]+', '+a+'&'+'&'.join(pc(v) for v in W4[f'{g}|{k}'])+r'\\')
(O/'tab_power.tex').write_text('\n'.join(l));N['Npowmid'],N['Npowone'],N['Npowsmall']=pc(W4['rgg1600|ind'][3]),pc(W4['rgg1600|ind'][4]),pc(W4['rgg400|ind'][5])
# figure
A=counties();W=rownorm(A);n=A.shape[0];I=sp.identity(n,format='csr');W2=W2off(W);k=np.asarray(A.sum(1)).ravel();dot=lambda a,b:float(a.multiply(b).sum())/n
lo=(k<=np.median(k))*1.;a1=lo/lo.mean()
def ati(T,C,H):
    Am=C+H;WT=W@T;G=np.array([[dot(a,WT)]+[dot(a,c) for c in C] for a in Am]);g=np.array([dot(a,T) for a in Am])
    th=np.linalg.solve(G,g);return th[1:].sum()/(1-th[0]),th[0]
def curve(w,gs):return np.array([[ati((I+g*(sp.diags(w)@W)).tocsr(),[I],[W])[0],ati((I+g*(sp.diags(w)@W)).tocsr(),[I],[A])[0],ati((I+g*(sp.diags(w)@W)).tocsr(),[I,W],[W2])[0] if g>0 else 1.,1+g] for g in gs])
gs=np.linspace(0,.6,61);C1,C2=curve(np.ones(n),gs),curve(a1,gs)
N['Nfivepct']=f2(gs[(C1[:,0]/C1[:,3]<1.05)].max());N['Nhalfpct']=f'{100*(C1[50,0]/C1[50,3]-1):.0f}';N['NlocalATI']=f2(C1[50,0]);N['NquarterATI']=f2(C1[25,0])
N['NuneqATIshare'],N['NuneqATInumber'],N['NuneqSDM'],N['Nlowshare']=f2(C2[20,0]),f2(C2[20,1]),f2(C2[20,2]),f'{100*lo.mean():.0f}'
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10.5,'axes.edgecolor':'#c2c2c2','xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#191919','pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(5.8,3.0),sharey=True)
ST=[('SAR, share','#257de0','-'),('SAR, number','#f47230','--'),('SDM','#00a888',':'),('Causal effect (ATE)','#191919','-')]
for a,C,t in zip(ax,(C1,C2),('(a) Equal spillovers','(b) Only units with few neighbours')):
    for i in(3,0,1,2):a.plot(gs,C[:,i],color=ST[i][1],ls=ST[i][2],lw=1.2 if i==3 else 1.9,label=ST[i][0],zorder=3 if i==3 else 4)
    a.set_title(t,fontsize=10,loc='left');a.set_xlabel(r'Average spillover $\gamma$');a.grid(axis='y',color='#e7e7e7',lw=.6);a.set_xlim(0,.6);a.spines[['top','right']].set_visible(False);a.set_axisbelow(True)
ax[0].set_ylabel('Average total effect');h_,l_=ax[0].get_legend_handles_labels();ax[0].legend(h_,l_,frameon=False,loc='upper left',fontsize=9)
fig.tight_layout();fig.savefig(O/'fig_local.pdf');fig.savefig(ROOT/'results/fig_local.png',dpi=130)
print(np.round(C1[[10,20,25,30,50]],3),'\n',np.round(C2[[10,20,30,50]],3))
S0=Setup(A,7,True);H2=W2
for m,a in(('local','local'),('thres','thres')):
    T0=Tmat(S0,m);WT0=W@T0;r0=lambda H:float(H.multiply(T0).sum()/H.multiply(WT0).sum());N['Nrhoone'+a],N['Nrhotwo'+a]=f2(r0(W)),f2(r0(H2))
# targeted coefficient for M=I+A, effects of neighbours' treatments
from scipy.optimize import brentq
T=(I+.5*W).toarray();Wd=W.toarray();MA=(I+A).toarray();tw=np.trace(Wd@T)/n
eff=lambda r:(np.trace(T)/n-r*tw)*(MA*np.linalg.inv(np.eye(n)-r*Wd)).sum()/n
N['Ntargetrho'],N['Ntargetshare']=f2(brentq(lambda r:eff(r)-(MA*T).sum()/n,0,.9)),f2(eff(X['local']['rho']))
(O/'numbers.tex').write_text('\n'.join(r'\newcommand{\%s}{%s}'%(a,b) for a,b in N.items())+'\n');print(N)
