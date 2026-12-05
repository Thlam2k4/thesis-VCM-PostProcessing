import os, glob, sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/workspace/yolov5')
from models.experimental import attempt_load
from mmedit.datasets.builder import DATASETS
from mmedit.datasets.sr_reds_multiple_gt_dataset import SRREDSMultipleGTDataset
from mmedit.models.builder import MODELS, LOSSES, build_loss
from mmedit.models.restorers.basic_restorer import BasicRestorer


@LOSSES.register_module(force=True)
class YoloTaskLoss(nn.Module):
    """Task-aware loss from a frozen YOLOv5. Detection-consistency: L1 between
    YOLO predictions on Ŷ and on Y (ảnh gốc)."""
    def __init__(self, weights='/workspace/yolov5/yolov5s.pt', task_weight=1.0):
        super().__init__()
        try:
            self.yolo = attempt_load(weights, device='cpu')
        except TypeError:
            self.yolo = attempt_load(weights)
        for p in self.yolo.parameters():
            p.requires_grad = False
        self.yolo.eval()
        self.task_weight = task_weight
        self.l1 = nn.L1Loss()
    def forward(self, out, gt):
        # out,gt: (N,3,h,w) in [0,1] RGB, h,w multiple of 32
        po = self.yolo(out)[0]           # (N, A, 85) inference tensor
        with torch.no_grad():
            pg = self.yolo(gt.detach())[0]
        return self.task_weight * self.l1(po, pg.detach())


@DATASETS.register_module(force=True)
class CustomREDSVideoDataset(SRREDSMultipleGTDataset):
    def load_annotations(self):
        infos=[]
        for fo in sorted([f for f in os.listdir(self.lq_folder) if os.path.isdir(os.path.join(self.lq_folder,f))]):
            lq=sorted(glob.glob(os.path.join(self.lq_folder,fo,'*.png')))
            gt=sorted(glob.glob(os.path.join(self.gt_folder,fo,'*.png')))
            if len(lq)<self.num_input_frames: continue
            for i in range(0,len(lq)-self.num_input_frames+1):
                infos.append(dict(lq_path=lq[i:i+self.num_input_frames], gt_path=gt[i:i+self.num_input_frames], key='{}/{:08d}'.format(fo,i)))
        return infos


@MODELS.register_module(force=True)
class CustomTaskRestorer(BasicRestorer):
    def __init__(self, generator, pixel_loss, perceptual_loss=None, task_loss=None,
                 train_cfg=None, test_cfg=None, pretrained=None):
        super().__init__(generator=generator, pixel_loss=pixel_loss, train_cfg=train_cfg, test_cfg=test_cfg, pretrained=pretrained)
        self.perceptual_loss = build_loss(perceptual_loss) if perceptual_loss else None
        self.task_loss = build_loss(task_loss) if task_loss else None
    def forward_train(self, lq, gt, *a, **k):
        losses=dict(); out=self.generator(lq)
        if out.shape[-2:]!=gt.shape[-2:]:
            out=F.interpolate(out.view(-1,*out.shape[2:]),size=gt.shape[-2:],mode='bilinear',align_corners=False).view(gt.shape)
        if self.pixel_loss is not None: losses['loss_pix']=self.pixel_loss(out,gt)
        b,t,c,h,w=out.shape; of=out.view(-1,c,h,w); gf=gt.view(-1,c,h,w)
        if self.perceptual_loss is not None:
            lp,ls=self.perceptual_loss(of,gf)
            if lp is not None: losses['loss_percep']=lp
            if ls is not None: losses['loss_style']=ls
        if self.task_loss is not None: losses['loss_task']=self.task_loss(of,gf)
        return dict(losses=losses, num_samples=len(gt.data), results=dict(lq=lq.data,gt=gt.data,output=out.data))
