from obj_crop_defs import *
# task1avg (2026-11-16): inference config only = task1 architecture; weights = conv/ckpt/task1avg_14_18.pth (avg of task1 it14000+it18000)
exp_name = 'conv_task1'
# task1 (2026-11-15): CTC-winning loss on HM: L1 + 1.0*task, no perceptual; train frames 100-199 at all 6 HM QPs
# same init / lr / seed / crops / stop rule as conv/task.py; adopted only if its best VAL mAP beats task (56.24)
model = dict(type='CustomTaskRestorer',
    generator=dict(type='IconVSR', mid_channels=64, num_blocks=30, spynet_pretrained='checkpoint/spynet.pth'),
    pixel_loss=dict(type='L1Loss', loss_weight=1.0, reduction='mean'),
    perceptual_loss=None,
    task_loss=dict(type='YoloTaskLoss', task_weight=1.0))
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
work_dir = './work_dirs/conv_task1'
load_from = '/sfu/pretrained/iconvsr_reds4.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
