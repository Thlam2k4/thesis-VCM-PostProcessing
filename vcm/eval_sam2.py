# BD-mIoU (segmentation) and BD-J (tracking) vs HM, same Bjontegaard integration as BD-mAP.
import json, os, numpy as np
ROOT = '/path/to/sfu_dl'
def bd(R, A, M, deg):
    lR = np.log10(R); p1 = np.polyfit(lR, A, deg); p2 = np.polyfit(lR, M, deg); lo, hi = min(lR), max(lR)
    return (np.polyval(np.polyint(p2), hi) - np.polyval(np.polyint(p2), lo) - (np.polyval(np.polyint(p1), hi) - np.polyval(np.polyint(p1), lo))) / (hi - lo)
clean = json.load(open(ROOT + '/_clean_all.json'))
CLS = {s: c for c, ss in [('D', ['BasketballPass', 'BlowingBubbles', 'BQSquare', 'RaceHorsesD']),
                          ('C', ['BasketballDrill', 'BQMall', 'PartyScene', 'RaceHorsesC']),
                          ('E', ['FourPeople', 'Johnny', 'KristenAndSara'])] for s in ss}
out = {}
MS = [('goc', 'IconVSR (pixel)'), ('oare', 'Đề xuất'), ('oaresam', 'Đề xuất + L_sam')]
for task, name in [('seg', 'BD-mIoU (phân đoạn, hộp GT)'), ('dts', 'BD-mask mAP (YOLO -> SAM 2)'), ('track', 'BD-J (theo vết SAM 2)')]:
    p = ROOT + '/_sam2_%s.json' % task
    if not os.path.exists(p): continue
    res = json.load(open(p)); out[task] = {}
    print('\n=== %s, điểm (×100), so với HM ===' % name)
    ms = [(m, n) for m, n in MS if any(m + '_q22' in v for v in res.values())]
    print('%-16s %3s' % ('seq', 'cls') + ''.join('%17s' % n for _, n in ms))
    for s in CLS:
        if s not in res: continue
        rows = sorted(clean[s]['rows'], key=lambda r: r[1])
        R = [r[1] for r in rows]; Q = [str(int(r[0])) for r in rows]
        hm = [res[s]['hm_q' + q] for q in Q]
        v = {m: bd(R, hm, [res[s][m + '_q' + q] for q in Q], 3) for m, _ in ms if m + '_q22' in res[s]}
        out[task][s] = v
        print('%-16s %3s' % (s, CLS[s]) + ''.join('%+17.3f' % v[m] if m in v else '%17s' % 'NA' for m, _ in ms))
    for c in 'DCE':
        ss = [s for s in out[task] if CLS[s] == c]
        if ss: print('%-20s' % ('TB Class ' + c) + ''.join('%+17.3f' % np.mean([out[task][s][m] for s in ss if m in out[task][s]]) for m, _ in ms))
    ss = list(out[task])
    print('%-20s' % 'TB tất cả' + ''.join('%+17.3f' % np.mean([out[task][s][m] for s in ss if m in out[task][s]]) for m, _ in ms) + '   (%d chuỗi)' % len(ss))
json.dump(out, open(ROOT + '/_sam2_bd.json', 'w'), indent=1)
