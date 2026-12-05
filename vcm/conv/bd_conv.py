# BD-mAP (vs HM) of the four converged models, YOLOv5s (c_*) and Faster R-CNN (frcnn_C_*), + mean PSNR.
import json, numpy as np, csv, collections
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/eval_oare.py').read().split("objc=bd_tag('objc')")[0])      # bd_tag, SEQS
CLS = {s: c for c, ss in [('D', ['BasketballPass', 'BlowingBubbles', 'BQSquare', 'RaceHorsesD']),
                          ('C', ['BasketballDrill', 'BQMall', 'PartyScene', 'RaceHorsesC']),
                          ('E', ['FourPeople', 'Johnny', 'KristenAndSara'])] for s in ss}
M = ['pix', 'task', 'oare', 'oaresam'] + [m for m in ('task1', 'task1avg', 'task2', 'pix1', 'task1c256', 'task1c256avg', 'tet', 'tetqp', 'stdf', 'bvpp_pix', 'bvpp_task', 'shindo', 'shindo2', 'liu', 'urie')
                                        if __import__('os').path.exists(ROOT + '/conv/best_%s.txt' % m)]
def bd_vs(pref, anchor):
    """BD of det prefix `pref` against det prefix `anchor` (same detector), HM bitrates"""
    out = {}
    for s in SEQS:
        R, A, Mm = [], [], []
        for r in clean[s]['rows']:
            qp = str(int(r[0])); m, a = tmap(pref, s, qp), tmap(anchor, s, qp)
            if m is None or a is None: continue
            R.append(r[1]); A.append(a); Mm.append(m)
        if len(R) < 3: continue
        o = np.argsort(R)
        out[s] = bd(list(np.array(R)[o]), list(np.array(A)[o]), list(np.array(Mm)[o]), 2 if len(R) == 3 else 3)
    out['_avg'] = float(np.mean([v for k, v in out.items() if k != '_avg']))
    return out
out = {}
for det, pre in [('YOLOv5s', 'c_%s'), ('FRCNN', 'frcnn_C_%s')]:
    for m in M:
        # each detector against ITS OWN HM anchor (bd_tag's anchor column is YOLOv5s-on-HM)
        r = bd_vs(pre % (m if det == 'YOLOv5s' else m.upper()), 'hm' if det == 'YOLOv5s' else 'frcnn_HM')
        out['%s/%s' % (det, m)] = r
        row = [np.mean([r[s] for s in CLS if CLS[s] == c and s in r]) for c in 'DCE'] + [np.mean([r[s] for s in CLS if s in r])]
        print('%-8s %-8s D %+.3f  C %+.3f  E %+.3f  avg %+.3f  (n=%d)' % (det, m, *row, len(r)))
ps = collections.defaultdict(list)
for row in csv.DictReader(open(ROOT + '/conv/psnr_conv.csv')):
    ps[row['method']].append(float(row['PSNR']))
for k, v in ps.items():
    print('PSNR %-10s %.3f (n=%d)' % (k, np.mean(v), len(v)))
json.dump(out, open(ROOT + '/conv/bd_conv.json', 'w'), indent=1)
