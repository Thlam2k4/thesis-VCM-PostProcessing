# 2026-12-05 full-resolution Shindo (paper architecture), variant a: global_res=False. Loss/lr/data identical to shindoa.
from shindo_defs import *
from obj_crop_defs import *
# Shindo et al. (IICAIET 2023, arXiv 2304.00689): 3 RRDB, loss = MSE(YOLO backbone features) only, Adam 1e-5.
exp_name = 'conv_shindofa'
model = dict(type='CustomTaskRestorer', generator=dict(type='ShindoRRDBFull', mid_channels=64, num_blocks=3, global_res=False),
    pixel_loss=dict(type='L1Loss', loss_weight=0.0, reduction='mean'), perceptual_loss=None,
    task_loss=dict(type='YoloFeatMSELoss', task_weight=1.0))
train_cfg = None
test_cfg = None
train_pipeline = [
    dict(type='LoadImageFromFileList', io_backend='disk', key='lq', flag='color'),
    dict(type='LoadImageFromFileList', io_backend='disk', key='gt', flag='color'),
    dict(type='ObjectAwarePairedCrop', gt_patch_size=128),
    dict(type='Flip', keys=['lq', 'gt'], direction='horizontal'),
    dict(type='Flip', keys=['lq', 'gt'], direction='vertical'),
    dict(type='RescaleToZeroOne', keys=['lq', 'gt']),
    dict(type='FramesToTensor', keys=['lq', 'gt']),
    dict(type='Collect', keys=['lq', 'gt'], meta_keys=['lq_path', 'gt_path']),
]
test_pipeline = train_pipeline
data = dict(workers_per_gpu=0, samples_per_gpu=1, train=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_multi', gt_folder='/sfu/train_gt_multi', num_input_frames=5, pipeline=train_pipeline, scale=1), val=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_multi', gt_folder='/sfu/train_gt_multi', num_input_frames=5, pipeline=train_pipeline, scale=1), test=dict(type='CustomREDSVideoDataset', lq_folder='/sfu/train_lq_multi', gt_folder='/sfu/train_gt_multi', num_input_frames=5, pipeline=train_pipeline, scale=1))
optimizers = dict(generator=dict(type='Adam', lr=1e-5, betas=(0.9, 0.999)))
total_iters = 4000                                # overridden per chunk
lr_config = dict(policy='Fixed', by_epoch=False)
checkpoint_config = dict(interval=4000)
evaluation = None
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
visual_config = None
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/conv_shindofa'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
