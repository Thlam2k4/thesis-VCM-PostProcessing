# task2 (2026-11-16): YoloTaskLoss with scale-normalised box terms. YOLOv5's decoded output has x,y,w,h in pixels
# (up to the crop size, 128) next to objectness/class probabilities in [0,1], so a plain L1 over all 85 channels is
# dominated by box geometry. Here x,w are divided by the input width and y,h by the input height, so every channel
# lies in ~[0,1]. task_weight is set (conv/calib_norm.py) so the loss magnitude matches YoloTaskLoss on the same data,
# i.e. only the balance between channels changes, not the task:pixel ratio. Existing YoloTaskLoss is untouched.
from obj_crop_defs import *
from mmedit.models.builder import LOSSES

@LOSSES.register_module(force=True)
class YoloTaskLossNorm(YoloTaskLoss):
    def forward(self, out, gt):
        h, w = out.shape[-2:]
        s = out.new_tensor([w, h, w, h])
        po = self.yolo(out)[0]
        with torch.no_grad():
            pg = self.yolo(gt.detach())[0]
        po = torch.cat([po[..., :4] / s, po[..., 4:]], -1)
        pg = torch.cat([pg[..., :4] / s, pg[..., 4:]], -1)
        return self.task_weight * self.l1(po, pg.detach())
