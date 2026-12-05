# SAM 2 tasks for the converged models (c_*): BD vs HM with the same Bjontegaard integration as eval_sam2.py,
# plus GT-based tracking (_sam2_trackgt.json: mIoU_box and success rate). Writes conv/sam2_bd_conv.json.
import json, os, numpy as np
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/eval_sam2.py').read().split('clean = json.load')[0])      # bd
clean = json.load(open(ROOT + '/_clean_all.json'))
CLS = {s: c for c, ss in [('D', ['BasketballPass', 'BlowingBubbles', 'BQSquare', 'RaceHorsesD']),
                          ('C', ['BasketballDrill', 'BQMall', 'PartyScene', 'RaceHorsesC']),
                          ('E', ['FourPeople', 'Johnny', 'KristenAndSara'])] for s in ss}
MS_ALL = ['c_pix', 'c_task', 'c_oare', 'c_oaresam', 'c_task1', 'c_task1avg', 'c_stdf', 'c_tetqp']   # STDF/TET (2026-12-02): only seg + dts
MS_BASE = MS_ALL[:6]
TASKS = [('seg', '', 'BD-mIoU (segmentation, GT-box prompts)'), ('dts', '', 'BD-mask mAP (detect-then-segment)'),
         ('track', '', 'BD-J (tracking vs SAM 2 on clean)'), ('trackgt', '', 'BD-mIoU_box (tracking vs GT)'),
         ('trackgt', '_sr', 'BD-success rate IoU>=0.5 (tracking vs GT)')]
out = {}
for task, suf, name in TASKS:
    MS = MS_ALL if task in ('seg', 'dts') else MS_BASE
    res = json.load(open(ROOT + '/_sam2_%s.json' % task)); key = task + suf; out[key] = {}
    print('\n=== %s, points (x100) vs HM ===' % name)
    print('%-16s %3s' % ('seq', 'cls') + ''.join('%12s' % m for m in MS))
    for s in CLS:
        rows = sorted(clean[s]['rows'], key=lambda r: r[1])
        R = [r[1] for r in rows]; Q = [str(int(r[0])) for r in rows]
        hm = [res[s]['hm_q%s%s' % (q, suf)] for q in Q]
        out[key][s] = {m: bd(R, hm, [res[s]['%s_q%s%s' % (m, q, suf)] for q in Q], 3) for m in MS}
        print('%-16s %3s' % (s, CLS[s]) + ''.join('%+12.3f' % out[key][s][m] for m in MS))
    avg = {}
    for c in 'DCE':
        ss = [s for s in out[key] if CLS[s] == c]
        avg[c] = {m: float(np.mean([out[key][s][m] for s in ss])) for m in MS}
        print('%-20s' % ('avg Class ' + c) + ''.join('%+12.3f' % avg[c][m] for m in MS))
    avg['all'] = {m: float(np.mean([out[key][s][m] for s in out[key]])) for m in MS}
    print('%-20s' % 'avg all (11)' + ''.join('%+12.3f' % avg['all'][m] for m in MS))
    out[key]['_avg'] = avg
# absolute GT-tracking numbers averaged over QPs and sequences, with the clean-video ceiling
g = json.load(open(ROOT + '/_sam2_trackgt.json')); QPS = '22 27 32 37 42 47'.split()
print('\n=== tracking vs GT, absolute (mean over 11 seqs x 6 QPs) ===')
absol = {}
for m in ['hm'] + MS_BASE:
    absol[m] = [float(np.mean([g[s]['%s_q%s%s' % (m, q, suf)] for s in g for q in QPS])) for suf in ('', '_sr')]
absol['clean'] = [float(np.mean([g[s]['clean'] for s in g])), float(np.mean([g[s]['clean_sr'] for s in g]))]
for m, (a, b) in absol.items(): print('%-12s mIoU_box %6.2f   success %6.2f' % (m, a, b))
print('objects', sum(g[s]['_n_obj'] for s in g), 'pairs', sum(g[s]['_n_pairs'] for s in g))
out['trackgt_abs'] = absol
json.dump(out, open(ROOT + '/conv/sam2_bd_conv.json', 'w'), indent=1)
