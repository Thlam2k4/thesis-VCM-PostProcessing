# Multi-task loss: SAM 2 feature-consistency term added to the OARE training (IconVSR + OARE + YOLO task loss).
# The SAM 2.1 Hiera-S image encoder (trunk + FPN neck, frozen) is re-implemented here for PyTorch 1.8 / Python 3.7
# (only change vs. upstream: manual attention instead of F.scaled_dot_product_attention); weights from
# sam2_ckpt/hiera_s_encoder.pth (image_encoder.* of sam2.1_hiera_small.pt). L_sam = mean_l L1(E_l(Ŷ), E_l(Y)),
# over the three FPN levels SAM 2 feeds to its mask decoder and memory encoder (stride 4, 8, 16; scalp=1).
import math, torch, torch.nn as nn, torch.nn.functional as F
from oare_defs import *                           # registers ObjAwareIconVSR, OARERestorer, ObjectAwarePairedCropMask
from mmedit.models.builder import MODELS
from mmedit.models.registry import LOSSES
from mmedit.models import build_loss


def window_partition(x, ws):
    B, H, W, C = x.shape
    ph, pw = (ws - H % ws) % ws, (ws - W % ws) % ws
    if ph or pw: x = F.pad(x, (0, 0, 0, pw, 0, ph))
    Hp, Wp = H + ph, W + pw
    x = x.view(B, Hp // ws, ws, Wp // ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, C)
    return x, (Hp, Wp)

def window_unpartition(x, ws, pad_hw, hw):
    (Hp, Wp), (H, W) = pad_hw, hw
    B = x.shape[0] // (Hp * Wp // ws // ws)
    x = x.reshape(B, Hp // ws, Wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, -1)
    return x[:, :H, :W, :]

def do_pool(x, pool):                             # (B,H,W,C) -> pooled (B,H',W',C)
    return x if pool is None else pool(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


# cuBLAS GEMM (Linear, bmm) fails with CUBLAS_STATUS_EXECUTION_FAILED on this GTX 1080 Ti + PyTorch 1.8/CUDA 11.1
# build (cuBLAS is statically linked), while cuDNN convolutions work. All matrix products below are therefore
# expressed as 1x1 / grouped convolutions -- mathematically identical, routed through cuDNN.
def linear(x, w, b):                              # x (..., Cin) @ w.T + b
    sh = x.shape
    y = F.conv2d(x.reshape(-1, sh[-1]).t().contiguous().view(1, sh[-1], -1, 1), w[:, :, None, None], b)
    return y.view(w.shape[0], -1).t().reshape(*sh[:-1], w.shape[0])

def bmm_nt(a, b):                                 # (B,n,d) x (B,m,d) -> (B,n,m) = a @ b.T
    B, n, d = a.shape; m = b.shape[1]
    y = F.conv1d(b.transpose(1, 2).reshape(1, B * d, m), a.reshape(B * n, d, 1), groups=B)
    return y.view(B, n, m)

def bmm_nn(a, v):                                 # (B,n,m) x (B,m,d) -> (B,n,d) = a @ v
    B, n, m = a.shape; d = v.shape[2]
    y = F.conv1d(a.transpose(1, 2).reshape(1, B * m, n), v.transpose(1, 2).reshape(B * d, m, 1), groups=B)
    return y.view(B, d, n).transpose(1, 2)


class Linear(nn.Linear):
    def forward(self, x):
        return linear(x, self.weight, self.bias)


class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out):
        super().__init__()
        self.layers = nn.ModuleList([Linear(d_in, d_hid), Linear(d_hid, d_out)])
    def forward(self, x):
        return self.layers[1](F.gelu(self.layers[0](x)))


class MultiScaleAttention(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_pool=None):
        super().__init__()
        self.num_heads, self.q_pool = num_heads, q_pool
        self.qkv = Linear(dim, dim_out * 3)
        self.proj = Linear(dim_out, dim_out)
    def forward(self, x):
        B, H, W, _ = x.shape
        q, k, v = torch.unbind(self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1), 2)
        if self.q_pool:
            q = do_pool(q.reshape(B, H, W, -1), self.q_pool)
            H, W = q.shape[1:3]
            q = q.reshape(B, H * W, self.num_heads, -1)
        nh, d = self.num_heads, q.shape[-1]
        q, k, v = [t.transpose(1, 2).reshape(-1, t.shape[1], d) for t in (q, k, v)]
        a = torch.softmax(bmm_nt(q, k) / math.sqrt(d), dim=-1)
        x = bmm_nn(a, v).view(B, nh, H * W, d).transpose(1, 2)
        return self.proj(x.reshape(B, H, W, -1))


class MultiScaleBlock(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_stride=None, window_size=0):
        super().__init__()
        self.dim, self.dim_out, self.window_size, self.q_stride = dim, dim_out, window_size, q_stride
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pool = nn.MaxPool2d(q_stride, q_stride) if q_stride else None
        self.attn = MultiScaleAttention(dim, dim_out, num_heads, q_pool=self.pool)
        self.norm2 = nn.LayerNorm(dim_out, eps=1e-6)
        self.mlp = MLP(dim_out, dim_out * 4, dim_out)
        if dim != dim_out: self.proj = Linear(dim, dim_out)
    def forward(self, x):
        shortcut = x; x = self.norm1(x)
        if self.dim != self.dim_out: shortcut = do_pool(self.proj(x), self.pool)
        ws = self.window_size
        if ws > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, ws)
        x = self.attn(x)
        if self.q_stride:
            ws = self.window_size // self.q_stride[0]
            H, W = shortcut.shape[1:3]
            pad_hw = (H + (ws - H % ws) % ws, W + (ws - W % ws) % ws)
        if self.window_size > 0: x = window_unpartition(x, ws, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class HieraS(nn.Module):                          # sam2.1_hiera_s trunk
    def __init__(self, embed_dim=96, num_heads=1, stages=(1, 2, 11, 2), global_att_blocks=(7, 10, 13),
                 window_spec=(8, 4, 14, 7), bkg=(7, 7)):
        super().__init__()
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        q_pool_blocks = [x + 1 for x in self.stage_ends[:-1]]
        self.patch_embed = nn.Module(); self.patch_embed.proj = nn.Conv2d(3, embed_dim, 7, 4, 3)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *bkg))
        self.pos_embed_window = nn.Parameter(torch.zeros(1, embed_dim, window_spec[0], window_spec[0]))
        self.blocks = nn.ModuleList(); cur = 1
        for i in range(sum(stages)):
            dim_out = embed_dim; ws = 0 if i in global_att_blocks else window_spec[cur - 1]
            if i - 1 in self.stage_ends:
                dim_out = embed_dim * 2; num_heads *= 2; cur += 1
            self.blocks.append(MultiScaleBlock(embed_dim, dim_out, num_heads,
                                               (2, 2) if i in q_pool_blocks else None, ws))
            embed_dim = dim_out
    def forward(self, x):
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        h, w = x.shape[1:3]
        pe = F.interpolate(self.pos_embed, size=(h, w), mode='bicubic', align_corners=False)
        pe = pe + self.pos_embed_window.repeat(1, 1, h // self.pos_embed_window.shape[2], w // self.pos_embed_window.shape[3])
        x = x + pe.permute(0, 2, 3, 1)
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.stage_ends: outs.append(x.permute(0, 3, 1, 2))
        return outs                               # strides 4, 8, 16, 32


class SAM2Encoder(nn.Module):
    """Hiera-S trunk + FpnNeck (nearest top-down on levels 2,3, scalp=1) -> FPN features at strides 4, 8, 16."""
    def __init__(self, weights=None):
        super().__init__()
        self.trunk = HieraS()
        self.neck = nn.Module(); self.neck.convs = nn.ModuleList()
        for c in (768, 384, 192, 96):
            s = nn.Sequential(); s.add_module('conv', nn.Conv2d(c, 256, 1)); self.neck.convs.append(s)
        if weights:
            sd = torch.load(weights, map_location='cpu')
            sd = {k: v for k, v in sd.items() if not k.startswith('neck.position_encoding')}
            print('[SAM2Encoder] load', weights, self.load_state_dict(sd, strict=True), flush=True)
    def forward(self, x):
        xs = self.trunk(x); n = len(xs) - 1; out = [None] * len(xs); prev = None
        for i in range(n, -1, -1):
            lat = self.neck.convs[n - i](xs[i])
            prev = lat + F.interpolate(prev, scale_factor=2.0, mode='nearest') if (i in (2, 3) and prev is not None) else lat
            out[i] = prev
        return out[:-1]


@LOSSES.register_module(force=True)
class SamFeatLoss(nn.Module):
    """L1 between frozen SAM 2 encoder features of Ŷ and of Y (ảnh gốc). Inputs (N,3,h,w) in [0,1], BGR (mmedit)."""
    def __init__(self, weights='/sfu/sam2_ckpt/hiera_s_encoder.pth', loss_weight=1.0, size=256):
        super().__init__()
        self.enc = SAM2Encoder(weights).eval()
        for p in self.enc.parameters(): p.requires_grad = False
        self.loss_weight, self.size = loss_weight, size
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def train(self, mode=True):                   # encoder always in eval mode
        super().train(mode); self.enc.eval(); return self
    def _prep(self, x):
        x = x.flip(1)                             # BGR -> RGB
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False)
        return (x - self.mean) / self.std
    def forward(self, out, gt):
        fo = self.enc(self._prep(out))
        with torch.no_grad():
            fg = self.enc(self._prep(gt.detach()))
        return self.loss_weight * sum(F.l1_loss(a, b.detach()) for a, b in zip(fo, fg)) / len(fo)


@MODELS.register_module(force=True)
class OARESamRestorer(OARERestorer):
    """OARE restorer + SAM 2 feature loss: L = L_pix + L_percep + λ L_task + β L_obj + γ L_sam."""
    def __init__(self, sam_loss=None, **kw):
        super().__init__(**kw)
        self.sam_loss = build_loss(sam_loss) if sam_loss else None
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
        if self.sam_loss is not None:
            losses['loss_sam'] = self.sam_loss(of, gf)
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
