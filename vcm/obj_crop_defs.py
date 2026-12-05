# Object-aware paired crop: crop 128x128 window centered on a random GT object.
from yolo_task_defs import *
import os, csv, numpy as np
from mmedit.datasets.registry import PIPELINES

@PIPELINES.register_module(force=True)
class ObjectAwarePairedCrop:
    """For each sample, crop a gt_patch_size window that CONTAINS a GT object
    (centered on a random box). Falls back to random crop if no boxes found."""
    def __init__(self, gt_patch_size=128, label_root='/sfu/labels',
                 meta_tsv='/sfu/seqs_dce.tsv', train_start=100):
        self.ps = gt_patch_size
        self.label_root = label_root
        self.train_start = train_start
        self.meta = {}
        for r in csv.DictReader(open(meta_tsv), delimiter='\t'):
            self.meta[r['key']] = (r['labeldir'], r['labelpref'])
    def _boxes(self, p0):
        d = os.path.basename(os.path.dirname(p0))      # <key>_q<QP>
        key = d.rsplit('_q', 1)[0]
        fidx = int(os.path.splitext(os.path.basename(p0))[0])   # 001..100
        frame = self.train_start + (fidx - 1)
        if key not in self.meta: return None
        ld, pf = self.meta[key]
        lp = os.path.join(self.label_root, ld, '%s_seq_%03d.txt' % (pf, frame))
        if not os.path.exists(lp): return None
        b = []
        for ln in open(lp):
            s = ln.split()
            if len(s) >= 5: b.append([float(s[1]), float(s[2])])  # cx,cy (norm)
        return b or None
    def __call__(self, results):
        lq, gt = results['lq'], results['gt']
        H, W = lq[0].shape[:2]; ps = self.ps
        boxes = self._boxes(results['lq_path'][0])
        if boxes:
            cx, cy = boxes[np.random.randint(len(boxes))]
            left = int(np.clip(cx * W - ps / 2, 0, max(0, W - ps)))
            top  = int(np.clip(cy * H - ps / 2, 0, max(0, H - ps)))
        else:
            left = np.random.randint(0, max(1, W - ps + 1))
            top  = np.random.randint(0, max(1, H - ps + 1))
        results['lq'] = [v[top:top+ps, left:left+ps, :] for v in lq]
        results['gt'] = [v[top:top+ps, left:left+ps, :] for v in gt]
        return results
