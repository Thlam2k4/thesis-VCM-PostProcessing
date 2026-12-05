# IconVSR with gradient checkpointing (2026-11-25), used only to fit larger training crops on an 11 GB GPU.
# Same modules / parameter names / maths as mmedit IconVSR.forward; activations of the residual trunks and of the
# x4 upsampling head are recomputed in the backward pass instead of being stored. Inference (no grad) is unchanged.
import torch
from torch.utils.checkpoint import checkpoint
from mmedit.models.registry import BACKBONES
from mmedit.models.backbones.sr_backbones.iconvsr import IconVSR
from mmedit.models.common import flow_warp


@BACKBONES.register_module(force=True)
class IconVSRCkpt(IconVSR):

    def _ck(self, fn, *args):
        if not (self.training and torch.is_grad_enabled()):
            return fn(*args)
        # dummy input that requires grad, so parameter gradients flow even when all real inputs are constants
        dummy = args[0].new_ones(1, requires_grad=True)
        return checkpoint(lambda d, *a: fn(*a), dummy, *args)

    def compute_refill_features(self, lrs, keyframe_idx):
        if self.padding == 2:
            lrs = [lrs[:, [4, 3]], lrs, lrs[:, [-4, -5]]]
        elif self.padding == 3:
            lrs = [lrs[:, [6, 5, 4]], lrs, lrs[:, [-5, -6, -7]]]
        lrs = torch.cat(lrs, dim=1)
        num_frames = 2 * self.padding + 1
        return {i: self._ck(self.edvr, lrs[:, i:i + num_frames].contiguous()) for i in keyframe_idx}

    def compute_flow(self, lrs):
        n, t, c, h, w = lrs.size()
        lrs_1 = lrs[:, :-1, :, :, :].reshape(-1, c, h, w)
        lrs_2 = lrs[:, 1:, :, :, :].reshape(-1, c, h, w)
        flows_backward = self._ck(self.spynet, lrs_1, lrs_2).view(n, t - 1, 2, h, w)
        flows_forward = None if self.is_mirror_extended else \
            self._ck(self.spynet, lrs_2, lrs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def _head(self, feat_prop, lr_curr):
        out = self.lrelu(self.upsample1(feat_prop))
        out = self.lrelu(self.upsample2(out))
        out = self.lrelu(self.conv_hr(out))
        out = self.conv_last(out)
        return out + self.img_upsample(lr_curr)

    def forward(self, lrs, QPs=None, slices=None, mvs=None):
        n, t, c, h_input, w_input = lrs.size()
        assert h_input >= 64 and w_input >= 64
        self.check_if_mirror_extended(lrs)
        lrs = self.spatial_padding(lrs)
        h, w = lrs.size(3), lrs.size(4)
        keyframe_idx = list(range(0, t, self.keyframe_stride))
        if keyframe_idx[-1] != t - 1:
            keyframe_idx.append(t - 1)
        flows_forward, flows_backward = self.compute_flow(lrs)
        feats_refill = self.compute_refill_features(lrs, keyframe_idx)

        outputs = []
        feat_prop = lrs.new_zeros(n, self.mid_channels, h, w)
        for i in range(t - 1, -1, -1):
            lr_curr = lrs[:, i, :, :, :]
            if i < t - 1:
                feat_prop = flow_warp(feat_prop, flows_backward[:, i, :, :, :].permute(0, 2, 3, 1))
            if i in keyframe_idx:
                feat_prop = self.backward_fusion(torch.cat([feat_prop, feats_refill[i]], dim=1))
            feat_prop = self._ck(self.backward_resblocks, torch.cat([lr_curr, feat_prop], dim=1))
            outputs.append(feat_prop)
        outputs = outputs[::-1]

        feat_prop = torch.zeros_like(feat_prop)
        for i in range(0, t):
            lr_curr = lrs[:, i, :, :, :]
            if i > 0:
                flow = flows_forward[:, i - 1] if flows_forward is not None else flows_backward[:, -i]
                feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
            if i in keyframe_idx:
                feat_prop = self.forward_fusion(torch.cat([feat_prop, feats_refill[i]], dim=1))
            feat_prop = self._ck(self.forward_resblocks, torch.cat([lr_curr, outputs[i], feat_prop], dim=1))
            outputs[i] = self._ck(self._head, feat_prop, lr_curr)
        return torch.stack(outputs, dim=1)[:, :, :, :4 * h_input, :4 * w_input]


# Object-aware crop for crops larger than a frame side: the window side is clipped to the largest multiple of 32
# that fits in the frame (YOLOv5 needs /32). Class D (416x240) -> 224x256; Class C/E -> full gt_patch_size.
import numpy as np
from mmedit.datasets.registry import PIPELINES
from obj_crop_defs import ObjectAwarePairedCrop


@PIPELINES.register_module(force=True)
class ObjectAwarePairedCrop32(ObjectAwarePairedCrop):
    def __call__(self, results):
        lq, gt = results['lq'], results['gt']
        H, W = lq[0].shape[:2]
        ph, pw = min(self.ps, H // 32 * 32), min(self.ps, W // 32 * 32)
        boxes = self._boxes(results['lq_path'][0])
        if boxes:
            cx, cy = boxes[np.random.randint(len(boxes))]
            left = int(np.clip(cx * W - pw / 2, 0, W - pw))
            top = int(np.clip(cy * H - ph / 2, 0, H - ph))
        else:
            left = np.random.randint(0, W - pw + 1)
            top = np.random.randint(0, H - ph + 1)
        results['lq'] = [v[top:top + ph, left:left + pw, :] for v in lq]
        results['gt'] = [v[top:top + ph, left:left + pw, :] for v in gt]
        return results
