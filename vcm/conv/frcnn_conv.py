# copy of frcnn_detect_oc.py for the convergence-protocol models (conv/)
import os,glob,json,csv,numpy as np,cv2,torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
ROOT=os.environ.get('SFU_ROOT','/path/to/sfu_dl'); DET=ROOT+'/det_multi'
SEQ=[r['key'] for r in csv.DictReader(open(ROOT+'/seqs_dce.tsv'),delimiter='\t')]
QPS=['22','27','32','37','42','47']
METH={'C_PIX':'png_rest_conv/pix/{s}/q{q}','C_TASK':'png_rest_conv/task/{s}/q{q}','C_TASK1':'png_rest_conv/task1/{s}/q{q}','C_TASK1AVG':'png_rest_conv/task1avg/{s}/q{q}','C_TASK1C256':'png_rest_conv/task1c256/{s}/q{q}','C_TASK1C256AVG':'png_rest_conv/task1c256avg/{s}/q{q}','C_PIX1':'png_rest_conv/pix1/{s}/q{q}','C_TASK2':'png_rest_conv/task2/{s}/q{q}','C_OARE':'png_rest_conv/oare/{s}/q{q}','C_OARESAM':'png_rest_conv/oaresam/{s}/q{q}','C_TET':'png_rest_conv/tet/{s}/q{q}','C_TETQP':'png_rest_conv/tetqp/{s}/q{q}','C_STDF':'png_rest_conv/stdf/{s}/q{q}','C_BVPP_PIX':'png_rest_conv/bvpp_pix/{s}/q{q}','C_BVPP_TASK':'png_rest_conv/bvpp_task/{s}/q{q}','C_SHINDO':'png_rest_conv/shindo/{s}/q{q}','C_SHINDO2':'png_rest_conv/shindo2/{s}/q{q}','C_LIU':'png_rest_conv/liu/{s}/q{q}','C_URIE':'png_rest_conv/urie/{s}/q{q}'}
CATS=['__background__','person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','N/A','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','N/A','backpack','umbrella','N/A','N/A','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','N/A','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','N/A','dining table','N/A','N/A','toilet','N/A','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','N/A','book','clock','vase','scissors','teddy bear','hair drier','toothbrush']
YOLO80=["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
Y={n:i for i,n in enumerate(YOLO80)}
tv2yolo={i:Y[n] for i,n in enumerate(CATS) if n in Y}
dev='cuda' if torch.cuda.is_available() else 'cpu'
model=fasterrcnn_resnet50_fpn(pretrained=True).eval().to(dev)
CONF=0.25;B=8
total=len(SEQ)*len(QPS)*len(METH);done=0
for s in SEQ:
    for q in QPS:
        for mname,tpl in METH.items():
            outp=os.path.join(DET,'frcnn_%s_q%s_%s.json'%(mname,q,s));done+=1
            if os.path.exists(outp):continue
            fs=sorted(glob.glob(os.path.join(ROOT,tpl.format(s=s,q=q),'*.png')))
            if not fs:continue
            res={}
            for i0 in range(0,len(fs),B):
                ims=[]
                for p in fs[i0:i0+B]:
                    im=cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB)
                    ims.append(torch.from_numpy(im).permute(2,0,1).float().div(255).to(dev))
                with torch.no_grad():outs=model(ims)
                for j,o in enumerate(outs):
                    bb=o['boxes'].cpu().numpy();sc=o['scores'].cpu().numpy();lb=o['labels'].cpu().numpy();boxes=[]
                    for k in range(len(sc)):
                        if sc[k]<CONF:continue
                        yc=tv2yolo.get(int(lb[k]))
                        if yc is None:continue
                        x1,y1,x2,y2=bb[k];boxes.append([float(x1),float(y1),float(x2),float(y2),float(sc[k]),yc])
                    res['%03d'%(i0+j+1)]=boxes
            json.dump(res,open(outp,'w'));print('[%d/%d] %s'%(done,total,os.path.basename(outp)),flush=True)
print('FRCNN DONE',flush=True)
