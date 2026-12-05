# copy of psnr_ssim_oc.py for the convergence-protocol models (conv/)
import os,glob,csv,numpy as np,cv2
ROOT='/path/to/sfu_dl'
SEQ=[r['key'] for r in csv.DictReader(open(ROOT+'/seqs_dce.tsv'),delimiter='\t')]
QPS=['22','27','32','37','42','47']
METH={'C_PIX':'png_rest_conv/pix/{s}/q{q}','C_TASK':'png_rest_conv/task/{s}/q{q}','C_TASK1':'png_rest_conv/task1/{s}/q{q}','C_TASK1AVG':'png_rest_conv/task1avg/{s}/q{q}','C_TASK1C256':'png_rest_conv/task1c256/{s}/q{q}','C_TASK1C256AVG':'png_rest_conv/task1c256avg/{s}/q{q}','C_PIX1':'png_rest_conv/pix1/{s}/q{q}','C_TASK2':'png_rest_conv/task2/{s}/q{q}','C_OARE':'png_rest_conv/oare/{s}/q{q}','C_OARESAM':'png_rest_conv/oaresam/{s}/q{q}','C_TET':'png_rest_conv/tet/{s}/q{q}','C_TETQP':'png_rest_conv/tetqp/{s}/q{q}','C_STDF':'png_rest_conv/stdf/{s}/q{q}','C_BVPP_PIX':'png_rest_conv/bvpp_pix/{s}/q{q}','C_BVPP_TASK':'png_rest_conv/bvpp_task/{s}/q{q}','C_SHINDO':'png_rest_conv/shindo/{s}/q{q}','C_SHINDO2':'png_rest_conv/shindo2/{s}/q{q}','C_LIU':'png_rest_conv/liu/{s}/q{q}','C_URIE':'png_rest_conv/urie/{s}/q{q}'}
def rd(p):
    im=cv2.imread(p); return None if im is None else cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
def psnr(a,b):
    m=np.mean((a.astype(np.float64)-b.astype(np.float64))**2)
    return 100.0 if m==0 else 10*np.log10(255.0**2/m)
def ssim(a,b):
    C1=(0.01*255)**2; C2=(0.03*255)**2; out=[]
    for c in range(3):
        x=a[:,:,c].astype(np.float64); y=b[:,:,c].astype(np.float64)
        mx=cv2.GaussianBlur(x,(11,11),1.5); my=cv2.GaussianBlur(y,(11,11),1.5)
        mx2,my2,mxy=mx*mx,my*my,mx*my
        sx=cv2.GaussianBlur(x*x,(11,11),1.5)-mx2
        sy=cv2.GaussianBlur(y*y,(11,11),1.5)-my2
        sxy=cv2.GaussianBlur(x*y,(11,11),1.5)-mxy
        smap=((2*mxy+C1)*(2*sxy+C2))/((mx2+my2+C1)*(sx+sy+C2))
        out.append(smap.mean())
    return float(np.mean(out))
rows=[('seq','qp','method','PSNR','SSIM')]; agg={}
# incremental: keep rows already in conv/psnr_conv.csv, compute only (seq, qp, method) that are missing
old={}
if os.path.exists(ROOT+'/conv/psnr_conv.csv'):
    for r in csv.DictReader(open(ROOT+'/conv/psnr_conv.csv')): old[(r['seq'],r['qp'],r['method'])]=(r['PSNR'],r['SSIM'])
for s in SEQ:
    clean=sorted(glob.glob(os.path.join(ROOT,'png_multi',s,'clean','*.png')))
    if not clean: print('no clean',s,flush=True); continue
    for q in QPS:
        for mname,tpl in METH.items():
            if (s,q,mname) in old:
                P,S=old[(s,q,mname)]; rows.append((s,q,mname,P,S)); agg.setdefault(mname,[]).append((float(P),float(S))); continue
            tfr=sorted(glob.glob(os.path.join(ROOT,tpl.format(s=s,q=q),'*.png')))
            if not tfr: continue
            n=min(len(clean),len(tfr)); ps=[];ss=[]
            for i in range(n):
                a=rd(clean[i]); b=rd(tfr[i])
                if a is None or b is None: continue
                if a.shape!=b.shape: b=cv2.resize(b,(a.shape[1],a.shape[0]))
                ps.append(psnr(a,b)); ss.append(ssim(a,b))
            if ps:
                P,S=float(np.mean(ps)),float(np.mean(ss))
                rows.append((s,q,mname,'%.3f'%P,'%.4f'%S)); agg.setdefault(mname,[]).append((P,S))
    print('done',s,flush=True)
open(ROOT+'/conv/psnr_conv.csv','w').write('\n'.join(','.join(map(str,r)) for r in rows))
print('\n=== TRUNG BÌNH (11 seq x 6 QP) ===')
for m in ['HM','GOCOC','OURSOC']:
    if m in agg:
        P=np.mean([x[0] for x in agg[m]]);S=np.mean([x[1] for x in agg[m]])
        print('  %-5s PSNR %.3f dB   SSIM %.4f'%(m,P,S))
print('saved conv/psnr_conv.csv')
