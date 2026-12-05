# Task Enhancement Tile (Partanen/Marie et al., PCS 2025) reproduction.
from yolo_task_defs import *
import torch, torch.nn as nn
from mmedit.models.builder import BACKBONES

@BACKBONES.register_module(force=True)
class TETGen(nn.Module):
    """A learned 3xNxN tile, spatially tiled over the frame and ADDED element-wise (eq.1).
    Only operation: x' = x + tile[i mod N, j mod N]. ~3 additions/pixel."""
    def __init__(self, tile=32):
        super().__init__()
        self.N = tile
        self.tile = nn.Parameter(torch.zeros(3, tile, tile))  # init identity (0)
    def init_weights(self, pretrained=None, strict=True):
        pass
    def forward(self, x, *a, **k):
        n, t, c, h, w = x.shape
        rh = (h + self.N - 1) // self.N
        rw = (w + self.N - 1) // self.N
        tiled = self.tile.repeat(1, rh, rw)[:, :h, :w]      # (3,h,w)
        return x + tiled.view(1, 1, c, h, w)
