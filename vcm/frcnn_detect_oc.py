import os,glob,json,csv,numpy as np,cv2,torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
ROOT=os.environ.get('SFU_ROOT','/path/to/sfu_dl'); DET=ROOT+'/det_multi'
SEQ=[r['key'] for r in csv.DictReader(open(ROOT+'/seqs_dce.tsv'),delimiter='\t')]
QPS=['22','27','32','37','42','47']
METH={'OURSOC':'png_rest_multi/objcrop/{s}/q{q}','GOCOC':'png_rest_multi/goc_oc/{s}/q{q}'}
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
