# TET re-reproduction faithful to Partanen et al. (PCS 2025), 2026-12-01.
# Differences fixed w.r.t. the first reproduction (conv/tet.py):
#   * one tile PER QP (a TET pool, selected by the decoder from the QP), each trained only on frames of its QP;
#   * loss = the detector's own training loss (YOLOv5 ComputeLoss: box + obj + cls) against COCO-style pseudo labels
#     produced by the detector on the uncompressed frame (paper: YOLO11x pseudo labels; only yolov5s.pt is available);
#   * AdamW, lr 3e-5, x0.9 every 2^14 iterations, batch 1, up to 10 x 2^14 iterations, tile 32x32, zero init;
#   * the tile is added at native resolution on the full frame (no crops), then the same letterbox(640) as
#     sfu_detect.py is applied differentiably, so training sees exactly the inference pipeline.
# Model selection keeps the thesis protocol: one common iteration count chosen on the validation set
# (frames 200-239, QP 32/42 -> tiles q32/q42), applied to all six tiles; test is run once afterwards.
# usage (inside zhm-yolo, /src = PnP-VCVE repo, /sfu = sfu_dl):
#   python tetqp.py labels
#   python tetqp.py train QP
#   python tetqp.py apply IT INROOT OUTROOT QPS NF        (QPS e.g. 32,42 ; writes OUTROOT/{seq}/q{qp}/*.png)
import sys, os, glob, json, random, time
sys.path.insert(0, '/src/yolov5')
import numpy as np, cv2, torch, torch.nn.functional as F, yaml
from models.experimental import attempt_load
from utils.general import non_max_suppression
from utils.loss import ComputeLoss

DEV = 'cuda'
R = '/sfu'; OUT = R + '/conv/tetqp'; os.makedirs(OUT, exist_ok=True)
TILE, IMG, CONF, IOU = 32, 640, 0.25, 0.45
STEP, NSTEP = 2 ** 14, 10                       # decay step and number of steps (paper Table I)
SAVE_EVERY = 2 ** 13
SEQS = 'BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara'.split()                            # checkpoints every 8192 iterations (20 candidates)


def load_model():
    try:
        m = attempt_load('/src/yolov5/yolov5s.pt', device=DEV)
    except TypeError:
        m = attempt_load('/src/yolov5/yolov5s.pt').to(DEV)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.hyp = yaml.safe_load(open('/src/yolov5/data/hyps/hyp.scratch-low.yaml'))
    return m


def letterbox_t(x):
    """Differentiable copy of utils.augmentations.letterbox(im, 640, stride=32, auto=False) for a (1,3,H,W) tensor."""
    H, W = x.shape[2:]
    r = min(IMG / H, IMG / W)
    nw, nh = int(round(W * r)), int(round(H * r))
    dw, dh = (IMG - nw) / 2, (IMG - nh) / 2
    if (nh, nw) != (H, W):
        x = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return F.pad(x, (left, right, top, bottom), value=114 / 255.)


def read_rgb(p):
    return torch.from_numpy(np.ascontiguousarray(cv2.imread(p)[:, :, ::-1].transpose(2, 0, 1))).to(DEV).float()[None] / 255.


def add_tile(x, t):
    H, W = x.shape[2:]
    rep = t.repeat(1, (H + TILE - 1) // TILE, (W + TILE - 1) // TILE)[:, :H, :W]
    return (x + rep[None]).clamp(0, 1)


def clean_dir(seq):
    return '%s/train_gt_multi/%s_q22' % (R, seq)


def labels():
    m = load_model(); lab = {}
    seqs = sorted({os.path.basename(d).rsplit('_q', 1)[0] for d in glob.glob(R + '/train_gt_multi/*_q22')})
    with torch.no_grad():
        for s in seqs:
            for p in sorted(glob.glob(clean_dir(s) + '/*.png')):
                lb = letterbox_t(read_rgb(p))
                pr = non_max_suppression(m(lb)[0], CONF, IOU)[0].cpu().numpy()
                rows = []
                for x1, y1, x2, y2, cf, cl in pr:
                    rows.append([int(cl), (x1 + x2) / 2 / IMG, (y1 + y2) / 2 / IMG, (x2 - x1) / IMG, (y2 - y1) / IMG])
                lab['%s/%s' % (s, os.path.basename(p))] = rows
            print(s, 'done', flush=True)
    json.dump(lab, open(OUT + '/pseudo_labels.json', 'w'))
    print('LABELS', len(lab), 'frames', sum(len(v) for v in lab.values()), 'boxes')


def train(qp):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    m = load_model(); crit = ComputeLoss(m)
    lab = json.load(open(OUT + '/pseudo_labels.json'))
    files = sorted(glob.glob('%s/train_lq_multi/*_q%s/*.png' % (R, qp)))
    keys = ['%s/%s' % (os.path.basename(os.path.dirname(f)).rsplit('_q', 1)[0], os.path.basename(f)) for f in files]
    tile = torch.zeros(3, TILE, TILE, device=DEV, requires_grad=True)
    opt = torch.optim.AdamW([tile], lr=3e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=STEP, gamma=0.9)
    t0 = time.time(); run = 0.
    for it in range(1, STEP * NSTEP + 1):
        i = random.randrange(len(files))
        x = letterbox_t(add_tile(read_rgb(files[i]), tile))
        tg = torch.tensor([[0] + r for r in lab[keys[i]]], device=DEV, dtype=torch.float32).view(-1, 6)
        p = m(x)[1]
        loss, _ = crit(p, tg)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        run += loss.item()
        if it % 1000 == 0:
            print('q%s it %d loss %.4f |t| %.4f  %.1f it/s' % (qp, it, run / 1000, tile.abs().mean().item(), it / (time.time() - t0)), flush=True)
            run = 0.
        if it % SAVE_EVERY == 0:
            torch.save(tile.detach().cpu(), '%s/tile_q%s_it%d.pt' % (OUT, qp, it))
    print('TRAIN DONE q%s' % qp, flush=True)


def apply(it, inroot, outroot, qps, nf):
    with torch.no_grad():
        for q in qps.split(','):
            t = torch.load('%s/tile_q%s_it%s.pt' % (OUT, q, it)).to(DEV)
            for s in SEQS:
                d = '%s/%s/q%s' % (inroot, s, q)
                if not os.path.isdir(d): continue
                od = '%s/%s/q%s' % (outroot, s, q); os.makedirs(od, exist_ok=True)
                for p in sorted(glob.glob(d + '/*.png'))[:int(nf)]:
                    y = add_tile(read_rgb(p), t)[0].permute(1, 2, 0).cpu().numpy()
                    cv2.imwrite(od + '/' + os.path.basename(p), (y[:, :, ::-1] * 255.).round().astype(np.uint8))
    print('APPLY DONE', it, qps, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    {'labels': lambda: labels(), 'train': lambda: train(a[1]),
     'apply': lambda: apply(a[1], a[2], a[3], a[4], a[5])}[a[0]]()
