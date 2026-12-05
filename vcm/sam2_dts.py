# Detect-then-segment: YOLOv5 boxes detected on each method's own frames are the SAM 2 prompts (realistic pipeline,
# no GT at inference). Reference = SAM 2 masks from GT boxes on the uncompressed frames (same reference as sam2_eval seg).
# Metric: mask AP@0.5 (class-aware, YOLO confidence as score, greedy matching on mask IoU) -> mask mAP per sequence.
# usage: python sam2_dts.py SEQ [SEQ ...]      (results merged into _sam2_dts.json; only missing methods run)
import os, sys, json, numpy as np, torch
from PIL import Image
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])        # SEQ, gt_for, ap_pr
CKPT, CFG = ROOT + '/sam2_ckpt/sam2.1_hiera_small.pt', 'configs/sam2.1/sam2.1_hiera_s.yaml'
QPS = ['22', '27', '32', '37', '42', '47']
METHODS = {'hm': (ROOT + '/png_multi/{s}/q{q}', 'hm'),
           'goc': (ROOT + '/png_rest_multi/goc_oc/{s}/q{q}', 'gococ'),
           'oare': (ROOT + '/png_rest_multi/oare/{s}/q{q}', 'oare'),
           'oaresam': (ROOT + '/png_rest_multi/oare_sam/{s}/q{q}', 'oaresam')}
for _m in ('pix', 'task', 'oare', 'oaresam', 'task1', 'task1avg', 'task2', 'pix1', 'task1c256', 'task1c256avg', 'stdf', 'tetqp', 'shindo2'):                             # models of the convergence protocol (conv/)
    METHODS['c_' + _m] = (ROOT + '/png_rest_conv/' + _m + '/{s}/q{q}', 'c_' + _m)
torch.backends.cuda.matmul.allow_tf32 = False

def run(s, res, pred, ms):
    gt = gt_for(s); clean = ROOT + '/png_multi/%s/clean' % s
    keys = sorted(k for k in gt if gt[k])
    classes = sorted({b[4] for k in keys for b in gt[k]})
    def masks(path, B):
        pred.set_image(np.array(Image.open(path).convert('RGB')))
        m, _, _ = pred.predict(box=np.array(B, np.float32), multimask_output=False)
        return m.reshape(len(B), -1) > 0
    ref = {k: (masks('%s/%s.png' % (clean, k), [b[:4] for b in gt[k]]), [b[4] for b in gt[k]]) for k in keys}
    out = {}
    for q in QPS:
        for m in ms:
            pdir, dname = METHODS[m]
            det = json.load(open('%s/det_multi/%s_q%s_%s.json' % (ROOT, dname, q, s)))
            ent = {c: [] for c in classes}
            for k in keys:
                R, rc = ref[k]; D = det.get(k, [])
                P = masks('%s/%s.png' % (pdir.format(s=s, q=q), k), [d[:4] for d in D]) if D else None
                used = [False] * len(rc)
                for j in sorted(range(len(D)), key=lambda j: -D[j][4]):
                    c = int(D[j][5])
                    if c not in ent: continue
                    best, bi = -1, -1
                    for i in range(len(rc)):
                        if used[i] or rc[i] != c: continue
                        u = np.logical_or(P[j], R[i]).sum()
                        v = np.logical_and(P[j], R[i]).sum() / u if u else 0
                        if v > best: best, bi = v, i
                    hit = best >= 0.5
                    if hit: used[bi] = True
                    ent[c].append((D[j][4], int(hit)))
            aps = []
            for c in classes:
                npos = sum(rc.count(c) for _, rc in ref.values())
                e = sorted(ent[c], key=lambda z: -z[0])
                tp = np.cumsum([x[1] for x in e]); fp = np.cumsum([1 - x[1] for x in e])
                aps.append(ap_pr(tp / npos, tp / np.maximum(tp + fp, 1e-9)) if len(e) else 0.)
            out['%s_q%s' % (m, q)] = float(np.mean(aps)) * 100
    res.setdefault(s, {}).update(out)

if __name__ == '__main__':
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(CFG, CKPT, device='cuda'))
    out = ROOT + '/_sam2_dts.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    for s in sys.argv[1:]:
        ms = [m for m in METHODS if os.path.exists('%s/det_multi/%s_q%s_%s.json' % (ROOT, METHODS[m][1], QPS[-1], s))
              and os.path.isdir(METHODS[m][0].format(s=s, q=QPS[0]))                       # images must exist too
              and any('%s_q%s' % (m, q) not in res.get(s, {}) for q in QPS)]      # only methods not yet evaluated
        if not ms: print('skip', s, flush=True); continue
        with torch.inference_mode():
            run(s, res, pred, ms)
        json.dump(res, open(out, 'w'), indent=1)
        print('done', s, {k: round(v, 2) for k, v in res[s].items() if k.endswith('_q37')}, flush=True)
