import json, os, numpy as np, csv

ROOT='/path/to/sfu_dl'
DET=ROOT+'/det_multi'
QPS=['22','27','32','37']

# read sequence metadata
SEQ={}
for r in csv.DictReader(open(ROOT+'/seqs_dce.tsv'), delimiter='\t'):
    SEQ[r['key']]=dict(W=int(r['W']),H=int(r['H']),fps=int(r['fps']),nf=int(r['nf']),
                       labeldir=r['labeldir'],labelpref=r['labelpref'])

def gt_for(key):
    m=SEQ[key]; W,H=m['W'],m['H']; d={}
    for fr in range(m['nf']):
        lp=os.path.join(ROOT,'labels',m['labeldir'],'%s_seq_%03d.txt'%(m['labelpref'],fr))
        if not os.path.exists(lp): continue
        boxes=[]
        for ln in open(lp):
            s=ln.split()
            if len(s)<5: continue
            c,cx,cy,w,h=int(s[0]),float(s[1]),float(s[2]),float(s[3]),float(s[4])
            boxes.append([(cx-w/2)*W,(cy-h/2)*H,(cx+w/2)*W,(cy+h/2)*H,c])
        d['%03d'%(fr+1)]=boxes
    return d

def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    iw=max(0,x2-x1);ih=max(0,y2-y1);I=iw*ih;U=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I
    return I/U if U>0 else 0
def ap_pr(rec,prec):
    mr=np.concatenate(([0],rec,[1]));mp=np.concatenate(([0],prec,[0]))
    for i in range(len(mp)-1,0,-1): mp[i-1]=max(mp[i-1],mp[i])
    idx=np.where(mr[1:]!=mr[:-1])[0]; return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))
def mapc(gtF,prF,thr,classes):
    aps=[]
    for c in classes:
        npos=0;ent=[]
        for k in gtF:
            g=[b for b in gtF[k] if b[4]==c];npos+=len(g);m=[False]*len(g)
            pr=sorted([b for b in prF.get(k,[]) if int(b[5])==c],key=lambda z:-z[4])
            for pb in pr:
                best=-1;bi=-1
                for gi,gb in enumerate(g):
                    if m[gi]:continue
                    i=iou(pb[:4],gb[:4])
                    if i>best:best=i;bi=gi
                if best>=thr and bi>=0:m[bi]=True;ent.append((pb[4],1))
                else:ent.append((pb[4],0))
        if npos==0:continue
        ent.sort(key=lambda z:-z[0])
        tp=np.cumsum([e[1] for e in ent]);fp=np.cumsum([1-e[1] for e in ent])
        aps.append(ap_pr(tp/npos,tp/np.maximum(tp+fp,1e-9)))
    return float(np.mean(aps)) if aps else 0.

def load(name):
    p=os.path.join(DET,name+'.json'); return json.load(open(p)) if os.path.exists(p) else None
def seq_map(key,cond):
    d=load('%s_%s'%(cond,key))
    if d is None: return None
    gt=gt_for(key); cls=sorted({b[4] for v in gt.values() for b in v})
    return mapc(gt,d,0.5,cls)

# bitrate
BR={}
for ln in open(ROOT+'/hm_multi/bitrate.csv').read().splitlines()[1:]:
    k,qp,byt,kbps=ln.split(','); BR[(k,qp)]=float(kbps)

def bd(R,A,M,deg):
    lR=np.log10(R); p1=np.polyfit(lR,A,deg);p2=np.polyfit(lR,M,deg)
    lo,hi=min(lR),max(lR)
    bm=(np.polyval(np.polyint(p2),hi)-np.polyval(np.polyint(p2),lo)-(np.polyval(np.polyint(p1),hi)-np.polyval(np.polyint(p1),lo)))/(hi-lo)
    q1=np.polyfit(A,lR,deg);q2=np.polyfit(M,lR,deg)
    ml,mh=max(min(A),min(M)),min(max(A),max(M))
    dr=(np.polyval(np.polyint(q2),mh)-np.polyval(np.polyint(q2),ml)-(np.polyval(np.polyint(q1),mh)-np.polyval(np.polyint(q1),ml)))/(mh-ml)
    return bm,(10**dr-1)*100

rows=[('seq','qp','kbps','HM_mAP','PostProc_mAP','delta')]
bdrows=[('seq','BD-mAP','BD-rate%')]
print('%-16s %5s %10s %8s %8s %8s'%('seq','qp','kbps','HM','Post','d'))
for key in SEQ:
    R=[];A=[];M=[]
    for qp in QPS:
        hm=seq_map(key,'hm_q%s'%qp); rs=seq_map(key,'rest_q%s'%qp)
        if hm is None or rs is None: continue
        kb=BR.get((key,qp));
        rows.append((key,qp,'%.3f'%kb if kb else 'NA','%.4f'%hm,'%.4f'%rs,'%+.4f'%(rs-hm)))
        print('%-16s %5s %10s %8.4f %8.4f %+8.4f'%(key,qp,('%.1f'%kb) if kb else 'NA',hm,rs,rs-hm))
        if kb: R.append(kb);A.append(hm);M.append(rs)
    if len(R)>=3:
        # drop saturated highest-rate point if non-monotonic, use deg=min(3,len-1)
        order=np.argsort(R); R=list(np.array(R)[order]);A=list(np.array(A)[order]);M=list(np.array(M)[order])
        deg=2 if len(R)==3 else 3
        try:
            bm,br=bd(R,A,M,deg); bdrows.append((key,'%+.4f'%bm,'%+.2f'%br)); print('   -> BD-mAP %+.4f  BD-rate %+.2f%%'%(bm,br))
        except Exception as e: print('   BD err',e)
open(ROOT+'/multi_map.csv','w').write('\n'.join(','.join(map(str,r)) for r in rows))
open(ROOT+'/multi_bd.csv','w').write('\n'.join(','.join(map(str,r)) for r in bdrows))
print('\nSaved multi_map.csv, multi_bd.csv')
