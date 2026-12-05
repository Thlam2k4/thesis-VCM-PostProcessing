# Inference cost of the post-processing network (GPU GTX 1080 Ti 11 GB), measured exactly as the test pipeline runs it
# (sfu_infer3.run: 5-frame segments, Class C/E split into 384x384 tiles with 32 px overlap, Class D full frame).
# Disk I/O is excluded (frames are loaded before timing); one warm-up pass per setting.
# usage (inside zhm-yolo): python /sfu/conv/timing.py CONFIG CHECKPOINT  -> prints a table and writes conv/timing.json
import sys, json, time, torch
sys.path.insert(0, '/sfu')
from sfu_infer3 import load_seq, run
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmedit.models import build_model

cfg, ckpt = sys.argv[1], sys.argv[2]
model = build_model(Config.fromfile(cfg).model, train_cfg=None, test_cfg=None)
load_checkpoint(model, ckpt, map_location='cpu', strict=False)
for k in ('task_loss', 'perceptual_loss', 'sam_loss'):
    if getattr(model, k, None) is not None: setattr(model, k, None)
model = model.to('cuda').eval()
nparam = sum(p.numel() for p in model.generator.parameters())
CASES = [('D', 'BasketballPass', 0), ('C', 'BQMall', 384), ('C', 'BQMall', 0), ('E', 'FourPeople', 384)]
res = {'params': nparam, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
for cls, seq, tile in CASES:
    arr, _ = load_seq('/sfu/png_multi/%s/q37' % seq, 100)
    lq = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    h, w = arr.shape[1:3]
    try:
        run(model, lq[:, :5], 5, tile, 32)                         # warm-up
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); run(model, lq, 5, tile, 32); torch.cuda.synchronize(); dt = time.time() - t0
        r = dict(cls=cls, seq=seq, res='%dx%d' % (w, h), tile=tile, frames=lq.shape[1],
                 ms_per_frame=1000 * dt / lq.shape[1], fps=lq.shape[1] / dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
    except RuntimeError as e:
        r = dict(cls=cls, seq=seq, res='%dx%d' % (w, h), tile=tile, error=str(e).split('\n')[0][:120])
    torch.cuda.empty_cache(); res['cases'].append(r); print(r, flush=True)
json.dump(res, open('/sfu/conv/timing.json', 'w'), indent=1)
print('params %.2fM' % (nparam / 1e6), 'TIMING DONE')
