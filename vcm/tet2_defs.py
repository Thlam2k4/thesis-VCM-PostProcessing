from tet_defs import *                            # TETGen (learned 3xNxN tile added to the frame), task loss
from obj_crop_defs import *
from mmedit.datasets.registry import PIPELINES


# TET's tile is indexed by absolute pixel position (i mod N, j mod N) at inference, so the training crop must
# start on the N-pixel grid; otherwise the tile is learned with a random phase shift. The earlier reproduction
# (HR_sfu_tet_*) used unaligned object crops and flips, which breaks this. Flips must not be used either.
@PIPELINES.register_module(force=True)
class ObjectAwarePairedCropGrid(ObjectAwarePairedCrop):
    def __init__(self, gt_patch_size=128, grid=32, **kw):
        super().__init__(gt_patch_size=gt_patch_size, **kw)
        self.grid = grid

    def __call__(self, results):
        lq, gt = results['lq'], results['gt']
        H, W = lq[0].shape[:2]; ps = self.ps; g = self.grid
        boxes = self._boxes(results['lq_path'][0])
        if boxes:
            cx, cy = boxes[np.random.randint(len(boxes))]
            left = int(np.clip(cx * W - ps / 2, 0, max(0, W - ps)))
            top = int(np.clip(cy * H - ps / 2, 0, max(0, H - ps)))
        else:
            left = np.random.randint(0, max(1, W - ps + 1))
            top = np.random.randint(0, max(1, H - ps + 1))
        left, top = left // g * g, top // g * g
        results['lq'] = [v[top:top + ps, left:left + ps, :] for v in lq]
        results['gt'] = [v[top:top + ps, left:left + ps, :] for v in gt]
        return results
