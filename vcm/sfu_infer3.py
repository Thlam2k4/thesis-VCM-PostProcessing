import argparse, glob, os
import mmcv, numpy as np, torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmedit.models import build_model
from mmedit.core import tensor2img

def load_seq(folder, nf):
    paths = sorted(glob.glob(os.path.join(folder, '*.png')))[:nf]
    imgs = [mmcv.imread(p, channel_order='rgb').astype(np.float32) / 255. for p in paths]
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return np.stack(imgs, 0), names

def gen_full(model, clip):
    # clip: (1,t,c,h,w) -> restored (1,t,c,h,w) at same h,w
    _, T, _, h, w = clip.shape
    o = model.generator(clip)
    b, tc, c, H, W = o.shape
    o = F.interpolate(o.view(-1, c, H, W), size=(h, w), mode='bilinear', align_corners=False)
    return o.view(b, tc, c, h, w)

def gen_tiled(model, clip, tile, ov):
    _, T, _, h, w = clip.shape
    out = torch.zeros_like(clip)
    wsum = torch.zeros((1, 1, 1, h, w), device=clip.device)
    step = tile - ov
    ys = list(range(0, max(1, h - ov), step)); xs = list(range(0, max(1, w - ov), step))
    for y in ys:
        for x in xs:
            y2 = min(y + tile, h); x2 = min(x + tile, w)
            y1 = max(0, y2 - tile); x1 = max(0, x2 - tile)
            sub = clip[:, :, :, y1:y2, x1:x2]
            r = gen_full(model, sub)
            out[:, :, :, y1:y2, x1:x2] += r
            wsum[:, :, :, y1:y2, x1:x2] += 1.0
            del r; torch.cuda.empty_cache()          # free cached blocks per tile (avoids fragmentation OOM on 720x720 tiles)
    return out / wsum.clamp(min=1.0)

def segments(T, chunk, minlen=5):
    # build [start,end) segments each >= minlen (merge trailing remainder)
    chunk = max(chunk, minlen)
    segs = [(s, min(s+chunk, T)) for s in range(0, T, chunk)]
    if len(segs) >= 2 and segs[-1][1]-segs[-1][0] < minlen:
        a, _ = segs[-2]; segs[-2:] = [(a, T)]
    return segs

def run(model, lq, chunk, tile, ov):
    _, T = lq.shape[:2]
    outs = []
    with torch.no_grad():
        for s, e in segments(T, chunk):
            sub = lq[:, s:e].to('cuda')                  # only the current chunk on GPU
            r = gen_tiled(model, sub, tile, ov) if tile > 0 else gen_full(model, sub)
            outs.append(r.clamp(0, 1).cpu()); torch.cuda.empty_cache()
    return torch.cat(outs, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('checkpoint')
    ap.add_argument('--inroot', required=True); ap.add_argument('--outroot', required=True)
    ap.add_argument('--seqs', required=True)       # comma keys
    ap.add_argument('--qps', default='22,27,32,37')
    ap.add_argument('--nf', type=int, default=100); ap.add_argument('--chunk', type=int, default=2)
    ap.add_argument('--tile', type=int, default=0); ap.add_argument('--ov', type=int, default=32)
    a = ap.parse_args()
    cfg = Config.fromfile(a.config)
    model = build_model(cfg.model, train_cfg=None, test_cfg=None)
    load_checkpoint(model, a.checkpoint, map_location='cpu', strict=False)
    for k in ('task_loss', 'perceptual_loss', 'sam_loss'):   # training-only nets (YOLO, VGG19, SAM 2): keep them off the GPU
        if getattr(model, k, None) is not None: setattr(model, k, None)
    model = model.to('cuda').eval()
    for seq in a.seqs.split(','):
        for qp in a.qps.split(','):
            fdir = os.path.join(a.inroot, seq, 'q'+qp)
            if not os.path.isdir(fdir):
                print('skip', fdir, flush=True); continue
            arr, names = load_seq(fdir, a.nf)
            h, w = arr.shape[1:3]
            lq = torch.from_numpy(arr).permute(0,3,1,2).unsqueeze(0).contiguous()   # stays on CPU
            rest = run(model, lq, a.chunk, a.tile, a.ov)[0]
            odir = os.path.join(a.outroot, seq, 'q'+qp); mmcv.mkdir_or_exist(odir)
            for i, nm in enumerate(names):
                mmcv.imwrite(tensor2img(rest[i], min_max=(0,1)), os.path.join(odir, nm+'.png'))
            print('done %s q%s (%dx%d) -> %d frames' % (seq, qp, w, h, rest.shape[0]), flush=True)
    print('INFER DONE', flush=True)

if __name__ == '__main__':
    main()
