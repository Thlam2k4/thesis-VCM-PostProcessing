from tet2_defs import *
exp_name = 'conv_tet'
# TET baseline (Task Enhancement Tile, PCS 2025) under the unified convergence protocol: same training data
# (train_lq_2qp, frames 100-199, QP 27/37), same validation-based checkpoint choice and stop rule as conv/*.py.
# Method-specific: one 3x32x32 tile trained with the YOLOv5s task loss only (as in the TET paper), lr 1e-3
# (a zero-initialised tile barely moves at 1e-5), grid-aligned object crops and no flips (the tile is position-indexed).
model = dict(type='CustomTaskRestorer',
    generator=dict(type='TETGen', tile=32),
    pixel_loss=dict(type='CharbonnierLoss', loss_weight=0.0, reduction='mean'),
    perceptual_loss=None,
    task_loss=dict(type='YoloTaskLoss', task_weight=1.0))
train_cfg = None
test_cfg = None
train_pipeline = [
    dict(type='LoadImageFromFileList', io_backend='disk', key='lq', flag='color'),
    dict(type='LoadImageFromFileList', io_backend='disk', key='gt', flag='color'),
    dict(type='ObjectAwarePairedCropGrid', gt_patch_size=128, grid=32),
    dict(type='RescaleToZeroOne', keys=['lq', 'gt']),
    dict(type='FramesToTensor', keys=['lq', 'gt']),
    dict(type='Collect', keys=['lq', 'gt'], meta_keys=['lq_path', 'gt_path']),
]
test_pipeline = train_pipeline
data = dict(workers_per_gpu=0, samples_per_gpu=1, train=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_2qp', gt_folder='/sfu/train_gt_2qp', num_input_frames=5, pipeline=train_pipeline, scale=1), val=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_2qp', gt_folder='/sfu/train_gt_2qp', num_input_frames=5, pipeline=train_pipeline, scale=1), test=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_2qp', gt_folder='/sfu/train_gt_2qp', num_input_frames=5, pipeline=train_pipeline, scale=1))
optimizers = dict(generator=dict(type='Adam', lr=1e-3, betas=(0.9, 0.999)))
total_iters = 4000                                # overridden per chunk
lr_config = dict(policy='Fixed', by_epoch=False)
checkpoint_config = dict(interval=4000)
evaluation = None
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
visual_config = None
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/conv_tet'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
