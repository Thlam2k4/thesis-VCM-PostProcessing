# Tracking accuracy against the REAL ground truth (not against SAM 2 on clean frames).
# SAM 2 video predictor is prompted with the GT boxes of the first annotated frame and propagates with its memory.
# GT identities: SFU labels have no track ids, so GT boxes are linked frame-to-frame (same class, greedy IoU >= 0.3);
# a GT track ends when its link breaks. For every (object, frame) on its GT track the predicted mask is turned into
# its bounding box and compared with the GT box:  mIoU_box (mean IoU, empty mask = 0) and success rate (IoU >= 0.5).
# usage: python sam2_track_gt.py SEQ [SEQ ...]        (results merged into _sam2_trackgt.json; only missing methods run)
import os, sys, json, shutil, tempfile, numpy as np, torch
from PIL import Image
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])        # SEQ, gt_for, iou (box)
CKPT, CFG = ROOT + '/sam2_ckpt/sam2.1_hiera_small.pt', 'configs/sam2.1/sam2.1_hiera_s.yaml'
QPS = ['22', '27', '32', '37', '42', '47']
METHODS = {'hm': ROOT + '/png_multi/{s}/q{q}'}
for m in ('pix', 'task', 'oare', 'oaresam', 'task1', 'task1avg', 'task2', 'pix1', 'task1c256', 'task1c256avg', 'stdf', 'tetqp'):                               # models of the convergence protocol
    METHODS['c_' + m] = ROOT + '/png_rest_conv/' + m + '/{s}/q{q}'
torch.backends.cuda.matmul.allow_tf32 = False

def frames(d): return sorted(f for f in os.listdir(d) if f.endswith('.png'))

def gt_tracks(gt, keys):
    """link GT boxes over consecutive frames -> list of {frame_idx: box} starting at frame 0"""
    tracks = [{0: b} for b in gt[keys[0]]]
    alive = list(range(len(tracks)))
    for t in range(1, len(keys)):
        cur = gt.get(keys[t], []); pairs = []
        for a in alive:
            pb = tracks[a][t - 1]
            for j, b in enumerate(cur):
                if b[4] == pb[4]:
                    v = iou(pb[:4], b[:4])
                    if v >= 0.3: pairs.append((v, a, j))
        used_a, used_j, nxt = set(), set(), []
        for v, a, j in sorted(pairs, reverse=True):
            if a in used_a or j in used_j: continue
            used_a.add(a); used_j.add(j); tracks[a][t] = cur[j]; nxt.append(a)
        alive = nxt
    return tracks

def run(s, res, ms, pred):
    gt = gt_for(s); clean = ROOT + '/png_multi/%s/clean' % s
    fl = frames(clean); keys = [f[:-4] for f in fl]
    k0 = next(i for i, k in enumerate(keys) if gt.get(k)); keys = keys[k0:]; fl = fl[k0:]
    T = gt_tracks(gt, keys); B = [t[0][:4] for t in T]
    def track(d):
        tmp = tempfile.mkdtemp(dir='/tmp')
        for i, f in enumerate(fl):
            Image.open(os.path.join(d, f)).convert('RGB').save('%s/%05d.jpg' % (tmp, i), quality=100, subsampling=0)
        st = pred.init_state(video_path=tmp, offload_video_to_cpu=True)
        for oid, b in enumerate(B):
            pred.add_new_points_or_box(st, frame_idx=0, obj_id=oid, box=np.array(b, np.float32))
        ious = []
        for fi, oids, logits in pred.propagate_in_video(st):
            if fi == 0: continue
            for j, o in enumerate(oids):
                if fi not in T[o]: continue
                m = (logits[j, 0] > 0).cpu().numpy(); ys, xs = np.nonzero(m)
                ious.append(iou([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], T[o][fi][:4]) if len(xs) else 0.)
        pred.reset_state(st); shutil.rmtree(tmp)
        return float(np.mean(ious)) * 100, float(np.mean(np.array(ious) >= 0.5)) * 100, len(ious)
    out = {}
    if 'clean' not in res.get(s, {}):
        out['clean'], out['clean_sr'], n = track(clean); out['_n_pairs'] = n; out['_n_obj'] = len(B)
    for q in QPS:
        for m in ms:
            out['%s_q%s' % (m, q)], out['%s_q%s_sr' % (m, q)], _ = track(METHODS[m].format(s=s, q=q))
    res.setdefault(s, {}).update(out)

if __name__ == '__main__':
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(CFG, CKPT, device='cuda')
    out = ROOT + '/_sam2_trackgt.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    for s in sys.argv[1:]:
        ms = [m for m in METHODS if all(os.path.isdir(METHODS[m].format(s=s, q=q)) for q in QPS)
              and any('%s_q%s' % (m, q) not in res.get(s, {}) for q in QPS)]
        if not ms and 'clean' in res.get(s, {}): print('skip', s, flush=True); continue
        with torch.inference_mode():
            run(s, res, ms, pred)
        json.dump(res, open(out, 'w'), indent=1)
        print('done', s, {k: round(v, 1) for k, v in res[s].items() if k.endswith('_q37') or k == 'clean'}, flush=True)
