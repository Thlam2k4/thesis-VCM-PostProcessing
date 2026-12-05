# Params and MACs per frame of the post-processing generators on a 416x240 (Class D) 5-frame clip, full frame, no tiling.
# MACs counted with forward hooks: Conv2d / ConvTranspose2d / Linear / mmcv (Modulated)DeformConv2d (sampling cost ignored).
import sys, json, torch, torch.nn as nn
sys.path.insert(0, "/sfu"); sys.path.insert(0, "/sfu/conv")
from mmcv import Config
from mmedit.models import build_model
try:
    from mmcv.ops import ModulatedDeformConv2d, DeformConv2d
    DCN = (ModulatedDeformConv2d, DeformConv2d)
except Exception: DCN = ()
res = {}
for name in sys.argv[1:]:
    cfg = Config.fromfile("/sfu/conv/%s.py" % name)
    m = build_model(cfg.model, train_cfg=None, test_cfg=None)
    g = m.generator.cuda().eval()
    macs = [0]
    def hook(mod, inp, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(mod, nn.Linear): macs[0] += o.numel() * mod.in_features
        else:
            k = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size,)*2
            cin = mod.in_channels // mod.groups
            macs[0] += o.numel() * cin * k[0] * k[1]
    for mod in g.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear) + DCN): mod.register_forward_hook(hook)
    T = 5; x = torch.rand(1, T, 3, 240, 416).cuda()
    with torch.no_grad():
        try: y = g(x)
        except TypeError: y = g(x[:, 2])
    nf = T if y.dim() == 5 else 1
    p = sum(q.numel() for q in g.parameters())
    res[name] = dict(params=p, gmac_per_frame=macs[0] / nf / 1e9, out_shape=list(y.shape))
    print(name, res[name], flush=True)
json.dump(res, open("/sfu/conv/flops.json", "w"), indent=1)
