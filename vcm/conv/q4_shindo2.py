# 2026-12-04: re-evaluation of ALL HM-protocol results on the low-bitrate range QP 37/42/47 (3 points, quadratic
# Bjontegaard fit), decided by the user for the thesis. Same detections / raw metrics as the 6-QP tables, only the QP
# set and the polynomial degree change. Writes conv/q3_all.json and prints a summary.
import json, numpy as np, os
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/eval_oare.py').read().split("objc=bd_tag('objc')")[0])            # tmap, clean, SEQS
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[1].split('bdrows=')[0])  # bd -> (BD-mAP, BD-rate)
Q3 = ['32', '37', '42', '47']; DEG = 3
CLS = {s: 'D' if i < 4 else 'C' if i < 8 else 'E' for i, s in enumerate(SEQS)}
M = ['pix', 'stdf', 'tetqp', 'shindo', 'shindo2', 'task', 'task1', 'task1avg']
PRE = {'yolo': (lambda m: 'c_' + m, 'hm'), 'frcnn': (lambda m: 'frcnn_C_' + m.upper(), 'frcnn_HM')}
def rq(s):
    """(bitrate, qp) for the 3 QPs, sorted by bitrate"""
    rows = sorted([r for r in clean[s]['rows'] if str(int(r[0])) in Q3], key=lambda r: r[1])
    return [r[1] for r in rows], [str(int(r[0])) for r in rows]
out = {'Q': Q3, 'deg': DEG, 'map': {}, 'bdmap': {}, 'bdrate': {}}
for det, (pf, anc) in PRE.items():
    mp = {'HM': {s: {q: tmap(anc, s, q) for q in ['22', '27'] + Q3} for s in SEQS}}
    for m in M:
        mp[m] = {s: {q: tmap(pf(m), s, q) for q in ['22', '27'] + Q3} for s in SEQS}
    out['map'][det] = mp
    # BD-rate eligibility (YOLO HM curve): mAP strictly decreasing with QP over 37 -> 42 -> 47
    for m in M:
        r = {}
        for s in SEQS:
            R, Q = rq(s); A = [mp['HM'][s][q] for q in Q]; B = [mp[m][s][q] for q in Q]
            if None in B: continue
            r[s] = bd(R, A, B, DEG)
        out['bdmap'][det + '/' + m] = {s: v[0] for s, v in r.items()}
        out['bdrate'][det + '/' + m] = {s: v[1] for s, v in r.items()}
ym = out['map']['yolo']['HM']
ELIG = [s for s in SEQS if ym[s]['32'] >= ym[s]['37'] > ym[s]['42'] > ym[s]['47']]
out['elig'] = ELIG
def summ(det, m):
    v = out['bdmap'][det + '/' + m]
    if len(v) < 11: return None
    cl = {c: float(np.mean([v[s] for s in SEQS if CLS[s] == c])) for c in 'DCE'}
    br = [out['bdrate'][det + '/' + m][s] for s in ELIG]
    brv = [x for x in br if abs(x) <= 100]
    return dict(avg=float(np.mean(list(v.values()))), cls=cl, pos=int(sum(x > 0 for x in v.values())),
                br_med=float(np.median(brv)), br_mean=float(np.mean(brv)), br_n=len(brv))
out['summary'] = {}
print('BD-rate eligible (HM YOLO mAP decreasing 37>42>47): %d/11 %s' % (len(ELIG), ELIG))
for det in PRE:
    print('\n=== %s, BD over QP %s (deg %d), points x100 ===' % (det, '/'.join(Q3), DEG))
    for m in M:
        S = summ(det, m)
        if S is None: print('%-9s (missing)' % m); continue
        out['summary'][det + '/' + m] = S
        print('%-9s avg %+7.3f  D %+7.3f C %+7.3f E %+7.3f  pos %2d/11  BD-rate med %+6.1f%% mean %+6.1f%% (n=%d)' % (
            m, S['avg'], S['cls']['D'], S['cls']['C'], S['cls']['E'], S['pos'], S['br_med'], S['br_mean'], S['br_n']))
# per-sequence table (YOLO + FRCNN), methods in the comparison table
print('\n=== per sequence BD-mAP (YOLO | FRCNN): pix stdf tetqp shindo task1avg ===')
for s in SEQS:
    print('%-15s %s' % (s, '  '.join('%+7.3f' % out['bdmap']['yolo/' + m][s] for m in ['pix', 'stdf', 'tetqp', 'shindo', 'task1avg'])) +
          '  |  ' + '  '.join('%+7.3f' % out['bdmap']['frcnn/' + m][s] for m in ['pix', 'stdf', 'tetqp', 'shindo', 'task1avg']))
print('\n=== BD-rate per eligible sequence (YOLO), task1avg ===')
for s in ELIG: print('%-15s %+7.1f%%' % (s, out['bdrate']['yolo/task1avg'][s]))
# recovered share of the compression loss over QP 37-47 (vs HM at QP 22)
rec = {}
for m in M:
    for grp in ['all', 'D', 'C', 'E']:
        ss = SEQS if grp == 'all' else [s for s in SEQS if CLS[s] == grp]
        num = sum(ym and out['map']['yolo'][m][s][q] - ym[s][q] for s in ss for q in Q3)
        den = sum(ym[s]['22'] - ym[s][q] for s in ss for q in Q3)
        rec[m + '_' + grp] = 100 * num / den
out['recovered'] = rec
drop = {grp: float(np.mean([ym[s]['22'] - ym[s][q] for s in (SEQS if grp == 'all' else [s for s in SEQS if CLS[s] == grp]) for q in Q3])) for grp in ['all', 'D', 'C', 'E']}
out['hm_drop'] = drop
print('\nHM drop QP22 -> mean(QP37-47):', {k: round(v, 1) for k, v in drop.items()})
print('recovered share (YOLO):', {k: round(v, 1) for k, v in rec.items() if k.split('_')[0] in ('pix', 'stdf', 'tetqp', 'shindo', 'task', 'task1avg')})
deg = [np.mean([ym[s]['22'] - ym[s][q] for q in Q3]) for s in SEQS]
r = np.corrcoef(deg, [out['bdmap']['yolo/task1avg'][s] for s in SEQS])[0, 1]; out['corr_r'] = float(r)
print('corr(BD-mAP task1avg, HM drop QP22 vs QP37-47) r = %.2f' % r)
# --- SAM 2 tasks ---
out['sam2'] = {}
for task, suf in [('seg', ''), ('dts', ''), ('track', ''), ('trackgt', '')]:
    res = json.load(open(ROOT + '/_sam2_%s.json' % task)); d = {}
    for m in ['c_pix', 'c_stdf', 'c_tetqp', 'c_task1avg', 'c_task']:
        if any(('%s_q%s%s' % (m, q, suf)) not in res[s0] for s0 in SEQS for q in Q3): continue
        v = {}
        for s in SEQS:
            R, Q = rq(s); v[s] = bd(R, [res[s]['hm_q%s%s' % (q, suf)] for q in Q], [res[s]['%s_q%s%s' % (m, q, suf)] for q in Q], DEG)[0]
        d[m] = dict(avg=float(np.mean(list(v.values()))), cls={c: float(np.mean([v[s] for s in SEQS if CLS[s] == c])) for c in 'DCE'})
    out['sam2'][task] = d
    print('SAM2 %-8s ' % task + '  '.join('%s %+.3f [D %+.3f C %+.3f E %+.3f]' % (m, x['avg'], x['cls']['D'], x['cls']['C'], x['cls']['E']) for m, x in d.items()))
# --- tracking-by-detection ---
out['mot'] = {}
for det in ['yolo', 'frcnn']:
    raw = json.load(open(ROOT + '/conv/mot_%s.json' % det))['raw']; keys = raw[SEQS[0]].keys()
    hmk = 'hm' if 'hm_q37' in keys else [k[:-4] for k in keys if k.endswith('_q37') and 'HM' in k.upper()][0]
    out['mot'][det] = {}
    for k, name in [(0, 'MOTA'), (1, 'IDF1')]:
        d = {}
        for m in sorted({kk[:-4] for kk in keys if kk.endswith('_q37')} - {hmk}):
            if not any(t in m.lower() for t in ('pix', 'stdf', 'tetqp', 'task1avg')): continue
            if m.lower().endswith('task1avg') is False and 'task1' in m.lower() and 'avg' not in m.lower(): continue
            v = {}
            for s in SEQS:
                R, Q = rq(s); v[s] = bd(R, [raw[s]['%s_q%s' % (hmk, q)][k] for q in Q], [raw[s]['%s_q%s' % (m, q)][k] for q in Q], DEG)[0]
            d[m] = dict(avg=float(np.mean(list(v.values()))), cls={c: float(np.mean([v[s] for s in SEQS if CLS[s] == c])) for c in 'DCE'},
                        pos=int(sum(x > 0 for x in v.values())), seq=v)
        out['mot'][det][name] = d
        print('MOT %-5s %-4s ' % (det, name) + '  '.join('%s %+.3f [D %+.3f C %+.3f E %+.3f] pos %d' % (m, x['avg'], x['cls']['D'], x['cls']['C'], x['cls']['E'], x['pos']) for m, x in d.items()))
json.dump(out, open(ROOT + '/conv/q4_shindo2.json', 'w'), indent=1)
