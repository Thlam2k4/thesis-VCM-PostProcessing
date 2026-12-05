# Early check: mean PSNR of a validation output folder vs clean frames (val_multi/{seq}/clean), QP 32 only.
# usage: python3 conv/val_psnr.py COND OUTROOT   -> prints "COND<TAB>psnr_all_q32<TAB>psnr_D_q32"
import sys, os, glob, numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cond, out = sys.argv[1], sys.argv[2].replace('/sfu', R, 1)
D = 'BasketballPass BlowingBubbles BQSquare RaceHorsesD'.split()
S = D + 'BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara'.split()
def ps(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2); return 100.0 if m == 0 else 10 * np.log10(255 ** 2 / m)
res = {}
for s in S:
    v = []
    for p in sorted(glob.glob('%s/%s/q32/*.png' % (out, s)))[::4]:
        g = cv2.imread('%s/val_multi/%s/clean/%s' % (R, s, os.path.basename(p))); o = cv2.imread(p)
        if g is not None and o is not None and g.shape == o.shape: v.append(ps(o, g))
    if v: res[s] = np.mean(v)
print('%s\t%.2f\t%.2f' % (cond, np.mean(list(res.values())) if res else -1, np.mean([res[s] for s in D if s in res]) if res else -1))
