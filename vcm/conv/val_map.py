# Validation mAP@0.5 (YOLOv5s) on the held-out frames 200-239 (QP 32/42) for one condition.
# usage: python3 conv/val_map.py COND          (dets in det_val/COND_{seq}_q{qp}.json, keys 001..040)
import sys, os, json, numpy as np
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])        # SEQ, mapc
SKIP, N, QPS = 200, 40, ['32', '42']
SEQS = 'BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara'.split()
def gt_val(key):
    m = SEQ[key]; W, H = m['W'], m['H']; d = {}
    for i in range(N):
        lp = os.path.join(ROOT, 'labels', m['labeldir'], '%s_seq_%03d.txt' % (m['labelpref'], SKIP + i))
        b = []
        if os.path.exists(lp):
            for ln in open(lp):
                s = ln.split()
                if len(s) < 5: continue
                c, cx, cy, w, h = int(s[0]), *map(float, s[1:5])
                b.append([(cx - w/2)*W, (cy - h/2)*H, (cx + w/2)*W, (cy + h/2)*H, c])
        d['%03d' % (i + 1)] = b
    return d
cond = sys.argv[1]; res = {}
for s in SEQS:
    gt = gt_val(s); cls = sorted({b[4] for v in gt.values() for b in v})
    for q in QPS:
        p = '%s/det_val/%s_%s_q%s.json' % (ROOT, cond, s, q)
        res['%s_q%s' % (s, q)] = mapc(gt, json.load(open(p)), 0.5, cls) * 100 if os.path.exists(p) else None
v = [x for x in res.values() if x is not None]
print('%s\t%.3f\t%d' % (cond, np.mean(v), len(v)))
json.dump(res, open('%s/conv/val_%s.json' % (ROOT, cond), 'w'), indent=1)
