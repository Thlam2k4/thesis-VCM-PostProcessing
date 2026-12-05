import os, glob, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from mmedit.datasets.builder import DATASETS
from mmedit.datasets.sr_reds_multiple_gt_dataset import SRREDSMultipleGTDataset
from mmedit.models.builder import MODELS, LOSSES, build_loss
from mmedit.models.restorers.basic_restorer import BasicRestorer


@LOSSES.register_module(force=True)
class DetTaskLoss(nn.Module):
    """Task-aware loss from a frozen Faster R-CNN (R50-FPN, COCO).
    use_feat: L1 on FPN backbone features. use_rpn: L1 on RPN head outputs
    (objectness + bbox deltas) = detection-region consistency."""
    def __init__(self, use_feat=True, use_rpn=False,
                 feat_levels=('0','1','2','3'), feat_weight=1.0, rpn_weight=1.0):
        super().__init__()
        det = fasterrcnn_resnet50_fpn(pretrained=True)
        self.backbone = det.backbone
        self.rpn_head = det.rpn.head if use_rpn else None
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        self.use_feat=use_feat; self.use_rpn=use_rpn
        self.feat_levels=list(feat_levels); self.feat_weight=feat_weight; self.rpn_weight=rpn_weight
        self.l1=nn.L1Loss()
    def _feats(self,x):
        x=(x-self.mean)/self.std
        return self.backbone(x)
    def forward(self, out, gt):
        fo=self._feats(out); fg=self._feats(gt.detach())
        loss=out.new_zeros(())
        if self.use_feat:
            lf=sum(self.l1(fo[l], fg[l].detach()) for l in self.feat_levels if l in fo)
            loss=loss+self.feat_weight*lf
        if self.use_rpn:
            order=[l for l in ['0','1','2','3','pool'] if l in fo]
            oo,bo=self.rpn_head([fo[l] for l in order])
            og,bg=self.rpn_head([fg[l].detach() for l in order])
            lr=sum(self.l1(a,b.detach()) for a,b in zip(oo,og))
            lr=lr+sum(self.l1(a,b.detach()) for a,b in zip(bo,bg))
            loss=loss+self.rpn_weight*lr
        return loss


@DATASETS.register_module(force=True)
class CustomREDSVideoDataset(SRREDSMultipleGTDataset):
    def load_annotations(self):
        infos=[]
        folders=sorted([f for f in os.listdir(self.lq_folder)
                        if os.path.isdir(os.path.join(self.lq_folder,f))])
        for fo in folders:
            lq=sorted(glob.glob(os.path.join(self.lq_folder,fo,'*.png')))
            gt=sorted(glob.glob(os.path.join(self.gt_folder,fo,'*.png')))
            n=len(lq)
            if n<self.num_input_frames: continue
            for i in range(0,n-self.num_input_frames+1):
                infos.append(dict(lq_path=lq[i:i+self.num_input_frames],
                                  gt_path=gt[i:i+self.num_input_frames],
                                  key='{}/{:08d}'.format(fo,i)))
        return infos


@MODELS.register_module(force=True)
class CustomTaskRestorer(BasicRestorer):
    def __init__(self, generator, pixel_loss, perceptual_loss=None, task_loss=None,
                 train_cfg=None, test_cfg=None, pretrained=None):
        super().__init__(generator=generator, pixel_loss=pixel_loss,
                         train_cfg=train_cfg, test_cfg=test_cfg, pretrained=pretrained)
        self.perceptual_loss = build_loss(perceptual_loss) if perceptual_loss else None
        self.task_loss = build_loss(task_loss) if task_loss else None
    def forward_train(self, lq, gt, *a, **k):
        losses=dict()
        out=self.generator(lq)
        if out.shape[-2:]!=gt.shape[-2:]:
            out=F.interpolate(out.view(-1,*out.shape[2:]),size=gt.shape[-2:],
                              mode='bilinear',align_corners=False).view(gt.shape)
        if self.pixel_loss is not None:
            losses['loss_pix']=self.pixel_loss(out,gt)
        b,t,c,h,w=out.shape
        of=out.view(-1,c,h,w); gf=gt.view(-1,c,h,w)
        if self.perceptual_loss is not None:
            lp,ls=self.perceptual_loss(of,gf)
            if lp is not None: losses['loss_percep']=lp
            if ls is not None: losses['loss_style']=ls
        if self.task_loss is not None:
            losses['loss_task']=self.task_loss(of,gf)
        return dict(losses=losses, num_samples=len(gt.data),
                    results=dict(lq=lq.data,gt=gt.data,output=out.data))
