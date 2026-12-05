# Uniform weight average of checkpoints (same run). usage: python avg_ckpt.py OUT IN1 IN2 [...]
import sys, torch
out, ins = sys.argv[1], sys.argv[2:]
sds = [torch.load(p, map_location='cpu')['state_dict'] for p in ins]
avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k]
       for k in sds[0]}
torch.save({'meta': {'averaged_from': ins}, 'state_dict': avg}, out); print('saved', out, len(avg), 'tensors')
