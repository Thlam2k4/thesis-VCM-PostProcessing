import json, os, numpy as np
ROOT='/path/to/sfu_dl'; DET=ROOT+'/det_multi'
exec(open(ROOT+'/sfu_map_multi.py').read().split('# bitrate')[0])   # gt_for, mapc
def bd(R,A,M,deg):
    lR=np.log10(R); p1=np.polyfit(lR,A,deg);p2=np.polyfit(lR,M,deg); lo,hi=min(lR),max(lR)
    return (np.polyval(np.polyint(p2),hi)-np.polyval(np.polyint(p2),lo)-(np.polyval(np.polyint(p1),hi)-np.polyval(np.polyint(p1),lo)))/(hi-lo)
clean=json.load(open(ROOT+'/_clean_all.json')); SEQS=list(clean.keys())
GT={}
def gtc(s):
    if s not in GT: g=gt_for(s); GT[s]=(g,sorted({b[4] for v in g.values() for b in v}))
    return GT[s]
def tmap(pref,s,qp):
    p=os.path.join(DET,'%s_q%s_%s.json'%(pref,qp,s))
    if not os.path.exists(p): return None
    g,cl=gtc(s); return mapc(g,json.load(open(p)),0.5,cl)*100.0
def bd_tag(pref):
    out={}
    for s in SEQS:
        R=[];A=[];M=[]
        for r in clean[s]['rows']:
            qp=str(int(r[0])); m=tmap(pref,s,qp)
            if m is None: continue
            R.append(r[1]);A.append(r[2]);M.append(m)
        if len(R)<3: continue
        o=np.argsort(R);R=list(np.array(R)[o]);A=list(np.array(A)[o]);M=list(np.array(M)[o])
        try: out[s]=bd(R,A,M,2 if len(R)==3 else 3)
        except: pass
    if out: out['_avg']=float(np.mean([v for k,v in out.items() if k!='_avg']))
    return out

objc=bd_tag('objc')   # OURS object-crop (+1.287)
oare=bd_tag('oare')   # OARE
res={'OURS_objc':objc,'OARE':oare}
json.dump(res, open(ROOT+'/_oare_bd.json','w'), indent=1)
def g(x): return ('%+.3f'%x) if isinstance(x,(int,float)) else 'NA'
print('%-16s %10s %10s %9s'%('seq','OURS(objc)','OARE','delta'))
for s in SEQS:
    d=(oare.get(s)-objc.get(s)) if (s in oare and s in objc) else None
    print('%-16s %10s %10s %9s'%(s,g(objc.get(s)),g(oare.get(s)),g(d)))
print('-'*48)
d=(oare.get('_avg')-objc.get('_avg')) if ('_avg' in oare and '_avg' in objc) else None
print('%-16s %10s %10s %9s'%('AVG',g(objc.get('_avg')),g(oare.get('_avg')),g(d)))
print('\nSaved _oare_bd.json')
