import sys, os, glob, json
sys.path.insert(0, '/src/yolov5')
import torch, numpy as np, cv2
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
try:
    model = attempt_load('/src/yolov5/yolov5s.pt', device=DEV)
except TypeError:
    model = attempt_load('/src/yolov5/yolov5s.pt').to(DEV)
model.eval()

CONF, IOU, NF = 0.25, 0.45, 100

def detect_dir(fdir, nf=NF):
    paths = sorted(glob.glob(os.path.join(fdir, '*.png')))[:nf]
    dets = {}
    with torch.no_grad():
        for p in paths:
            im0 = cv2.imread(p)
            img = letterbox(im0, 640, stride=32, auto=False)[0][:, :, ::-1].transpose(2, 0, 1)
            t = torch.from_numpy(np.ascontiguousarray(img)).to(DEV).float() / 255.
            if t.ndim == 3:
                t = t.unsqueeze(0)
            pr = non_max_suppression(model(t)[0], CONF, IOU)[0]
            k = os.path.splitext(os.path.basename(p))[0]
            b = []
            if pr is not None and len(pr):
                pr[:, :4] = scale_boxes(t.shape[2:], pr[:, :4], im0.shape).round()
                for *xy, cf, cl in pr.cpu().numpy():
                    b.append([float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), float(cf), int(cl)])
            dets[k] = b
    return dets

# manifest: JSON list of [name, dir]
manifest = json.load(open(sys.argv[1]))
outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
for i, (name, d) in enumerate(manifest):
    if not os.path.isdir(d):
        print('SKIP (missing)', name, d, flush=True); continue
    dets = detect_dir(d)
    json.dump(dets, open(os.path.join(outdir, name + '.json'), 'w'))
    nd = sum(len(v) for v in dets.values())
    print('[%d/%d] %-28s frames=%d dets=%d' % (i + 1, len(manifest), name, len(dets), nd), flush=True)
print('DETECT DONE', flush=True)
