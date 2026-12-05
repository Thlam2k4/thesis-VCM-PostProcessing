# Tracking-by-detection (multi-object tracking) on the test frames: each method's own YOLOv5s detections
# (det_multi/<prefix>_q<QP>_<seq>.json, conf >= CONF) are linked by one fixed, identical IoU tracker; the result is
# scored against GT tracks with MOTA and IDF1 (py-motmetrics, match IoU >= 0.5), then BD over the 6 QPs vs HM.
# Settings: CONF 0.4, association IoU 0.3 class-aware (Hungarian), MAX_AGE 5 frames; detections restricted to the
# classes present in the sequence's GT, exactly like the mAP protocol (unlabelled COCO classes are not errors).
# GT identities: SFU has no track ids, so GT boxes are linked frame-to-frame (same class, Hungarian IoU >= 0.3).
import json, sys, numpy as np, motmetrics as mm
from scipy.optimize import linear_sum_assignment
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])        # SEQ, gt_for
exec(open(ROOT + '/eval_sam2.py').read().split('clean = json.load')[0])     # bd
CONF, ASSOC, MAX_AGE, MATCH = 0.4, 0.3, 5, 0.5
QPS = '22 27 32 37 42 47'.split()
SEQS = 'BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara'.split()
CLS = {s: 'D' if i < 4 else 'C' if i < 8 else 'E' for i, s in enumerate(SEQS)}
DET = sys.argv[1] if len(sys.argv) > 1 else 'yolo'
MS = {'yolo': {'hm': 'hm', 'c_pix': 'c_pix', 'c_task': 'c_task', 'c_oare': 'c_oare', 'c_oaresam': 'c_oaresam', 'c_task1': 'c_task1', 'c_task1avg': 'c_task1avg', 'c_stdf': 'c_stdf', 'c_tetqp': 'c_tetqp', 'c_shindo2': 'c_shindo2'},
      'frcnn': {'hm': 'frcnn_HM', 'c_pix': 'frcnn_C_PIX', 'c_task': 'frcnn_C_TASK', 'c_oare': 'frcnn_C_OARE',
                'c_oaresam': 'frcnn_C_OARESAM', 'c_task1': 'frcnn_C_TASK1', 'c_task1avg': 'frcnn_C_TASK1AVG', 'c_stdf': 'frcnn_C_STDF', 'c_tetqp': 'frcnn_C_TETQP', 'c_shindo2': 'frcnn_C_SHINDO2'}}[DET]

def iou_mat(A, B):
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(a[:, None] + b[None, :] - inter, 1e-9)

def link(frames, max_age):
    """frames: list of [[x1,y1,x2,y2,cls], ...] -> list of {id: box} per frame (IoU tracker, class-aware)."""
    tracks, nid, out = {}, 0, []            # id -> (box, cls, last_seen)
    for t, boxes in enumerate(frames):
        ids = [i for i, (_, _, ls) in tracks.items() if t - ls <= max_age]
        cur = {}
        if ids and boxes:
            M = iou_mat([tracks[i][0] for i in ids], [b[:4] for b in boxes])
            for a, i in enumerate(ids):
                for j, b in enumerate(boxes):
                    if tracks[i][1] != b[4]: M[a, j] = 0
            r, c = linear_sum_assignment(-M)
            used = set()
            for a, j in zip(r, c):
                if M[a, j] >= ASSOC:
                    tracks[ids[a]] = (boxes[j][:4], boxes[j][4], t); cur[ids[a]] = boxes[j][:4]; used.add(j)
        else:
            used = set()
        for j, b in enumerate(boxes):
            if j not in used:
                tracks[nid] = (b[:4], b[4], t); cur[nid] = b[:4]; nid += 1
        out.append(cur)
    return out

def score(gt_tr, hyp_tr):
    acc = mm.MOTAccumulator(auto_id=True)
    for g, h in zip(gt_tr, hyp_tr):
        gi, hi = list(g), list(h)
        D = 1 - iou_mat([g[i] for i in gi], [h[i] for i in hi]) if gi and hi else np.empty((len(gi), len(hi)))
        D[D > 1 - MATCH] = np.nan
        acc.update(gi, hi, D)
    r = mm.metrics.create().compute(acc, metrics=['mota', 'idf1', 'num_switches'], name='x')
    return float(r['mota'].iloc[0]) * 100, float(r['idf1'].iloc[0]) * 100, int(r['num_switches'].iloc[0])

clean = json.load(open(ROOT + '/_clean_all.json'))
res = {}
for s in SEQS:
    gt = gt_for(s); keys = sorted(gt)                         # '001'.. test frames
    gcls = {b[4] for k in keys for b in gt[k]}                 # only GT classes, as in the mAP protocol (mapc)
    gt_tr = link([gt[k] for k in keys], 1)                    # GT ids: consecutive-frame linking only (age 1 = previous frame)
    res[s] = {}
    for m, pre in MS.items():
        for q in QPS:
            det = json.load(open('%s/det_multi/%s_q%s_%s.json' % (ROOT, pre, q, s)))
            fr = [[d[:4] + [int(d[5])] for d in det.get(k, []) if d[4] >= CONF and int(d[5]) in gcls] for k in keys]
            res[s]['%s_q%s' % (m, q)] = score(gt_tr, link(fr, MAX_AGE))
out = {'settings': dict(DET=DET, CONF=CONF, ASSOC=ASSOC, MAX_AGE=MAX_AGE, MATCH=MATCH), 'raw': res, 'bd': {}}
for k, name in [(0, 'MOTA'), (1, 'IDF1')]:
    print('\n=== %s: BD-%s vs HM (points), detector %s ===' % (DET, name, DET))
    print('%-16s %3s' % ('seq', 'cls') + ''.join('%11s' % m for m in MS if m != 'hm'))
    bdm = {}
    for s in SEQS:
        rows = sorted(clean[s]['rows'], key=lambda r: r[1]); R = [r[1] for r in rows]; Q = [str(int(r[0])) for r in rows]
        hm = [res[s]['hm_q' + q][k] for q in Q]
        bdm[s] = {m: bd(R, hm, [res[s]['%s_q%s' % (m, q)][k] for q in Q], 3) for m in MS if m != 'hm'}
        print('%-16s %3s' % (s, CLS[s]) + ''.join('%+11.3f' % bdm[s][m] for m in bdm[s]))
    for c in 'DCE':
        print('%-20s' % ('avg Class ' + c) + ''.join('%+11.3f' % np.mean([bdm[s][m] for s in SEQS if CLS[s] == c]) for m in bdm[SEQS[0]]))
    print('%-20s' % 'avg all (11)' + ''.join('%+11.3f' % np.mean([bdm[s][m] for s in SEQS]) for m in bdm[SEQS[0]]))
    out['bd'][name] = bdm
    print('absolute %s per QP (mean 11 seqs):' % name)
    for q in QPS:
        print('  QP%s ' % q + ''.join('%11.2f' % np.mean([res[s]['%s_q%s' % (m, q)][k] for s in SEQS]) for m in MS))
json.dump(out, open('%s/conv/mot_%s.json' % (ROOT, DET), 'w'), indent=1)
