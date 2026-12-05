# Extra machine tasks with SAM 2 (no human mask labels in SFU-HW-Objects -> reference = SAM 2 on the uncompressed frames)
#   A) image segmentation : GT boxes of every frame as prompts -> mIoU vs masks on clean frames
#   B) video tracking     : GT boxes of the first annotated frame only, propagated with SAM 2 memory -> J (region IoU) vs clean
# usage: python sam2_eval.py {seg|track} SEQ [SEQ ...]      (results merged into _sam2_<task>.json; only missing methods run)
import os, sys, json, shutil, tempfile, numpy as np, torch
from PIL import Image
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])        # SEQ, gt_for
CKPT, CFG = ROOT + '/sam2_ckpt/sam2.1_hiera_small.pt', 'configs/sam2.1/sam2.1_hiera_s.yaml'
QPS = ['22', '27', '32', '37', '42', '47']
METHODS = {'hm': ROOT + '/png_multi/{s}/q{q}',                       # HM anchor (decoded)
           'goc': ROOT + '/png_rest_multi/goc_oc/{s}/q{q}',          # IconVSR (pixel) = backbone
           'oare': ROOT + '/png_rest_multi/oare/{s}/q{q}',           # proposed
           'oaresam': ROOT + '/png_rest_multi/oare_sam/{s}/q{q}'}    # proposed + SAM 2 feature loss (multi-task)
for _m in ('pix', 'task', 'oare', 'oaresam', 'task1', 'task1avg', 'task2', 'pix1', 'task1c256', 'task1c256avg', 'stdf', 'tetqp'):                             # models of the convergence protocol (conv/)
    METHODS['c_' + _m] = ROOT + '/png_rest_conv/' + _m + '/{s}/q{q}'
torch.backends.cuda.matmul.allow_tf32 = False

def frames(d): return sorted(f for f in os.listdir(d) if f.endswith('.png'))
def iou(a, b):
    u = np.logical_or(a, b).sum()
    return None if u == 0 else np.logical_and(a, b).sum() / u
def conds(s, ms):
    return [(m + '_q' + q, METHODS[m].format(s=s, q=q)) for q in QPS for m in ms]

def run_seg(s, res, ms):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(CFG, CKPT, device='cuda'))
    gt = gt_for(s); clean = ROOT + '/png_multi/%s/clean' % s
    acc = {c: [] for c, _ in conds(s, ms)}
    for f in frames(clean):
        boxes = gt.get(f[:-4], [])
        if not boxes: continue
        B = np.array([b[:4] for b in boxes], np.float32)
        def masks(d):
            pred.set_image(np.array(Image.open(os.path.join(d, f)).convert('RGB')))
            m, _, _ = pred.predict(box=B, multimask_output=False)
            return m.reshape(len(B), *m.shape[-2:]) > 0
        ref = masks(clean)
        for c, d in conds(s, ms):
            m = masks(d)
            acc[c] += [v for v in (iou(ref[i], m[i]) for i in range(len(B))) if v is not None]
    res.setdefault(s, {}).update({c: float(np.mean(v)) * 100 for c, v in acc.items()})

def run_track(s, res, ms):
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(CFG, CKPT, device='cuda')
    gt = gt_for(s); clean = ROOT + '/png_multi/%s/clean' % s
    fl = frames(clean)
    k0 = next(i for i, f in enumerate(fl) if gt.get(f[:-4]))           # first annotated frame
    B = [b[:4] for b in gt[fl[k0][:-4]]]
    def track(d):
        tmp = tempfile.mkdtemp(dir='/tmp')
        for i, f in enumerate(fl[k0:]):                                # SAM 2 video loader reads <idx>.jpg
            Image.open(os.path.join(d, f)).convert('RGB').save('%s/%05d.jpg' % (tmp, i), quality=100, subsampling=0)
        st = pred.init_state(video_path=tmp, offload_video_to_cpu=True)
        for oid, b in enumerate(B):
            pred.add_new_points_or_box(st, frame_idx=0, obj_id=oid, box=np.array(b, np.float32))
        out = {}
        for fi, oids, logits in pred.propagate_in_video(st):
            out[fi] = {o: (logits[j, 0] > 0).cpu().numpy() for j, o in enumerate(oids)}
        pred.reset_state(st); shutil.rmtree(tmp)
        return out
    with torch.inference_mode():
        ref = track(clean)
        r = {}
        for c, d in conds(s, ms):
            m = track(d)
            v = [iou(ref[fi][o], m[fi][o]) for fi in ref if fi > 0 for o in ref[fi]]
            r[c] = float(np.mean([x for x in v if x is not None])) * 100
    res.setdefault(s, {}).update(dict(r, _n_obj=len(B), _n_frames=len(fl) - k0))

if __name__ == '__main__':
    task, seqs = sys.argv[1], sys.argv[2:]
    out = ROOT + '/_sam2_%s.json' % task
    res = json.load(open(out)) if os.path.exists(out) else {}
    for s in seqs:
        ms = [m for m in METHODS if os.path.isdir(METHODS[m].format(s=s, q=QPS[0]))
              and any('%s_q%s' % (m, q) not in res.get(s, {}) for q in QPS)]      # only methods not yet evaluated
        if not ms: print('skip', s, flush=True); continue
        with torch.inference_mode():
            (run_seg if task == 'seg' else run_track)(s, res, ms)
        json.dump(res, open(out, 'w'), indent=1)
        print('done', task, s, {k: round(v, 2) for k, v in res[s].items() if k.endswith('_q37')}, flush=True)
