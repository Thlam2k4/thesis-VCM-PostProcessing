import sys, torch
sys.path.insert(0, '/sfu/conv')
from mmcv import Config
from mmedit.models import build_model
cfg = Config.fromfile('/sfu/conv/task1avg.py' if __import__('os').path.exists('/sfu/conv/task1avg.py') else '/sfu/conv/task1.py')
m = build_model(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)
m.train()
y = m.task_loss.yolo
print('task_loss type', type(m.task_loss).__name__, '| yolo.training after model.train():', y.training)
x = torch.rand(2, 3, 128, 128)
o = y(x)
print('output[0] type/shape in train mode:', type(o[0]).__name__, tuple(o[0].shape) if hasattr(o[0], 'shape') else '')
y.eval(); o2 = y(x)
print('output[0] shape in eval mode:', tuple(o2[0].shape))
