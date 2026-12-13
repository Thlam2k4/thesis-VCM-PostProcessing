import os, csv, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from obj_crop_defs import *                      # registers ObjectAwarePairedCrop + yolo_task_defs
from mmedit.datasets.registry import PIPELINES
from mmedit.models.builder import MODELS, BACKBONES
from mmedit.models.backbones.sr_backbones.iconvsr import IconVSR
from yolo_task_defs import CustomTaskRestorer


# ---------------- Generator: IconVSR + OARE head ----------------
@BACKBONES.register_module(force=True)
class ObjAwareIconVSR(nn.Module):
    """IconVSR backbone (kept) + Object-Aware Residual Enhancement head.
    out = Ŷ_base + M⊙R, with M an objectness map (sigmoid), R a residual."""
    def __init__(self, oare_ch=32, vsr_ckpt=None, **vsr_kwargs):
        super().__init__()
        self.vsr = IconVSR(**vsr_kwargs)
        self.trunk = nn.Sequential(
            nn.Conv2d(3, oare_ch, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(oare_ch, oare_ch, 3, 1, 1), nn.ReLU(inplace=True))
        self.obj = nn.Conv2d(oare_ch, 1, 3, 1, 1)
        self.detail = nn.Conv2d(oare_ch, 3, 3, 1, 1)
        self.last_maps = None
        if vsr_ckpt:
            self._load_vsr(vsr_ckpt)

    def _load_vsr(self, ckpt):
        try:
            sd = torch.load(ckpt, map_location='cpu')
            sd = sd.get('state_dict', sd)
            vsd = {k[len('generator.'):]: v for k, v in sd.items() if k.startswith('generator.')}
            m, u = self.vsr.load_state_dict(vsd, strict=False)
            print('[OARE] init vsr from %s: loaded=%d missing=%d unexpected=%d' % (ckpt, len(vsd), len(m), len(u)), flush=True)
        except Exception as e:
            print('[OARE] vsr init FAILED:', e, flush=True)

    def forward(self, lqs):                       # (N,T,3,h,w)
        N, T, C, h, w = lqs.shape
        base = self.vsr(lqs)                      # (N,T,3,4h,4w)
        base = base.view(N * T, base.shape[2], base.shape[3], base.shape[4])
        base = F.interpolate(base, size=(h, w), mode='bilinear', align_corners=False)  # (N*T,3,h,w)
        f = self.trunk(base)
        M = torch.sigmoid(self.obj(f))            # (N*T,1,h,w)
        R = self.detail(f)                        # (N*T,3,h,w)
        out = base + M * R
        self.last_maps = M.view(N, T, 1, h, w)
        return out.view(N, T, 3, h, w)

    def init_weights(self, pretrained=None, strict=True):
        pass                                      # spynet already loaded in IconVSR.__init__; vsr_ckpt handled in __init__


# ---------------- Restorer: adds objectness BCE loss ----------------
@MODELS.register_module(force=True)
class OARERestorer(CustomTaskRestorer):
    def __init__(self, obj_weight=0.1, **kw):
        super().__init__(**kw)
        self.obj_weight = obj_weight

    def forward(self, lq, gt=None, mask=None, test_mode=False, **kwargs):
        if test_mode:
            return super().forward(lq, gt=gt, test_mode=True, **kwargs)
        return self.forward_train(lq, gt, mask=mask)

    def forward_train(self, lq, gt, mask=None, *a, **k):
        losses = dict()
        out = self.generator(lq)
        if out.shape[-2:] != gt.shape[-2:]:
            out = F.interpolate(out.view(-1, *out.shape[2:]), size=gt.shape[-2:],
                                mode='bilinear', align_corners=False).view(gt.shape)
        if self.pixel_loss is not None:
            losses['loss_pix'] = self.pixel_loss(out, gt)
        b, t, c, h, w = out.shape
        of = out.view(-1, c, h, w); gf = gt.view(-1, c, h, w)
        if self.perceptual_loss is not None:
            lp, ls = self.perceptual_loss(of, gf)
            if lp is not None: losses['loss_percep'] = lp
            if ls is not None: losses['loss_style'] = ls
        if self.task_loss is not None:
            losses['loss_task'] = self.task_loss(of, gf)
        M = getattr(self.generator, 'last_maps', None)
        if mask is not None and M is not None:
            mf = mask.view(-1, 1, mask.shape[-2], mask.shape[-1]).float()
            Mf = M.view(-1, 1, M.shape[-2], M.shape[-1])
            if Mf.shape[-2:] != mf.shape[-2:]:
                mf = F.interpolate(mf, size=Mf.shape[-2:], mode='nearest')
            losses['loss_obj'] = self.obj_weight * F.binary_cross_entropy(
                Mf.clamp(1e-6, 1 - 1e-6), mf.clamp(0, 1))
        return dict(losses=losses, num_samples=len(gt.data),
                    results=dict(lq=lq.data, gt=gt.data, output=out.data))


# ---------------- Crop that also emits the GT objectness mask ----------------
@PIPELINES.register_module(force=True)
class ObjectAwarePairedCropMask:
    def __init__(self, gt_patch_size=128, label_root='/sfu/labels',
                 meta_tsv='/sfu/seqs_dce.tsv', train_start=100):
        self.ps = gt_patch_size; self.label_root = label_root; self.train_start = train_start
        self.meta = {}
        for r in csv.DictReader(open(meta_tsv), delimiter='\t'):
            self.meta[r['key']] = (r['labeldir'], r['labelpref'])

    def _boxes(self, p0):                          # returns list of [cx,cy,w,h] normalized
        d = os.path.basename(os.path.dirname(p0)); key = d.rsplit('_q', 1)[0]
        fidx = int(os.path.splitext(os.path.basename(p0))[0])
        frame = self.train_start + (fidx - 1)
        if key not in self.meta: return None
        ld, pf = self.meta[key]
        lp = os.path.join(self.label_root, ld, '%s_seq_%03d.txt' % (pf, frame))
        if not os.path.exists(lp): return None
        b = []
        for ln in open(lp):
            s = ln.split()
            if len(s) >= 5:
                b.append([float(s[1]), float(s[2]), float(s[3]), float(s[4])])
        return b or None

    def __call__(self, results):
        lq, gt = results['lq'], results['gt']
        H, W = lq[0].shape[:2]; ps = self.ps
        paths = results['lq_path']
        boxes0 = self._boxes(paths[0])
        if boxes0:
            cx, cy, _, _ = boxes0[np.random.randint(len(boxes0))]
            left = int(np.clip(cx * W - ps / 2, 0, max(0, W - ps)))
            top = int(np.clip(cy * H - ps / 2, 0, max(0, H - ps)))
        else:
            left = np.random.randint(0, max(1, W - ps + 1)); top = np.random.randint(0, max(1, H - ps + 1))
        results['lq'] = [v[top:top + ps, left:left + ps, :] for v in lq]
        results['gt'] = [v[top:top + ps, left:left + ps, :] for v in gt]
        masks = []
        for p in paths:
            m = np.zeros((ps, ps, 1), dtype=np.float32)
            for cx, cy, bw, bh in (self._boxes(p) or []):
                x1 = cx * W - bw * W / 2; y1 = cy * H - bh * H / 2
                x2 = cx * W + bw * W / 2; y2 = cy * H + bh * H / 2
                xx1 = int(np.clip(x1 - left, 0, ps)); yy1 = int(np.clip(y1 - top, 0, ps))
                xx2 = int(np.clip(x2 - left, 0, ps)); yy2 = int(np.clip(y2 - top, 0, ps))
                if xx2 > xx1 and yy2 > yy1: m[yy1:yy2, xx1:xx2, 0] = 1.0
            masks.append(m)
        results['mask'] = masks
        return results
