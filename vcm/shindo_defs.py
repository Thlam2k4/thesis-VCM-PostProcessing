# Shindo et al. (IICAIET 2023) reproduction: ESRGAN/RRDB post-proc + YOLO-backbone-feature MSE loss.
from yolo_task_defs import *
import sys, torch, torch.nn as nn
sys.path.insert(0, '/workspace/yolov5')
from models.experimental import attempt_load
from mmedit.models.builder import BACKBONES, LOSSES
from mmedit.models.backbones.sr_backbones.rrdb_net import RRDBNet

@BACKBONES.register_module(force=True)
class ShindoRRDB(nn.Module):
    def __init__(self, mid_channels=64, num_blocks=3):
        super().__init__()
        self.net = RRDBNet(in_channels=3, out_channels=3, mid_channels=mid_channels,
                           num_blocks=num_blocks, upscale_factor=1)
    def init_weights(self, pretrained=None, strict=True):
        pass
    def forward(self, x, *a, **k):
        n, t, c, h, w = x.shape
        y = self.net(x.reshape(n * t, c, h, w))
        return y.reshape(n, t, c, h, w)

@LOSSES.register_module(force=True)
class YoloFeatMSELoss(nn.Module):
    def __init__(self, weights='/workspace/yolov5/yolov5s.pt', task_weight=1.0, layers=(4, 6, 9)):
        super().__init__()
        try:
            self.yolo = attempt_load(weights, device='cpu')
        except TypeError:
            self.yolo = attempt_load(weights)
        for p in self.yolo.parameters():
            p.requires_grad = False
        self.yolo.eval()
        self.task_weight = task_weight
        self.mse = nn.MSELoss()
        self.layers = list(layers)
        self._feats = {}
        seq = self.yolo.model
        for i in self.layers:
            seq[i].register_forward_hook(self._mk(i))
    def _mk(self, i):
        def hook(m, inp, out):
            self._feats[i] = out
        return hook
    def _extract(self, x):
        self._feats = {}
        self.yolo(x)
        return {i: self._feats[i] for i in self.layers}
    def forward(self, out, gt):
        fo = self._extract(out)
        with torch.no_grad():
            fg = self._extract(gt.detach())
        loss = 0
        for i in self.layers:
            loss = loss + self.mse(fo[i], fg[i].detach())
        return self.task_weight * loss


# ---- 2026-12-05: architecture as written in the paper (arXiv 2304.00689 Sec. III): "three RRDBs, two convolutional
# layers, and two activation functions", at FULL resolution. ShindoRRDB above used mmedit RRDBNet(upscale_factor=1),
# which pixel-unshuffles x4 and upsamples back with nearest+conv, i.e. ran the RRDBs at 1/4 resolution (deviation).
from mmedit.models.backbones.sr_backbones.rrdb_net import RRDB as _RRDB

@BACKBONES.register_module(force=True)
class ShindoRRDBFull(nn.Module):
    """conv -> LReLU -> 3 x RRDB -> LReLU -> conv, full resolution. global_res=True: out = x + net(x), last conv
    zero-initialised so training starts from the identity (the paper does not state either way)."""
    def __init__(self, mid_channels=64, num_blocks=3, growth_channels=32, global_res=False):
        super().__init__()
        self.conv_first = nn.Conv2d(3, mid_channels, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(mid_channels, growth_channels) for _ in range(num_blocks)])
        self.conv_last = nn.Conv2d(mid_channels, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.global_res = global_res
        if global_res:
            nn.init.zeros_(self.conv_last.weight); nn.init.zeros_(self.conv_last.bias)
    def init_weights(self, pretrained=None, strict=True):
        pass
    def forward(self, x, *a, **k):
        n, t, c, h, w = x.shape
        z = x.reshape(n * t, c, h, w)
        y = self.conv_last(self.lrelu(self.body(self.lrelu(self.conv_first(z)))))
        if self.global_res:
            y = y + z
        return y.reshape(n, t, c, h, w)
