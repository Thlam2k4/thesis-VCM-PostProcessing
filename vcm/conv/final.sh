#!/bin/bash
# Final TEST evaluation of the converged models (checkpoint chosen on validation, conv/best_<M>.txt).
# usage: conv/final.sh MODEL [MODEL ...]
cd /path/to/sfu_dl
REPO=/path/to/PnP-VCVE; LOG=/path/to/sfu_dl/conv/final.log
SEQS="BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara"
DKML="docker run --rm --gpus all -v $REPO:/workspace -v /path/to/sfu_dl:/sfu -e PYTHONPATH=/workspace:/sfu -w /workspace zhm-yolo:latest bash -lc"
DKDET="docker run --rm --gpus all -v $REPO:/src -v /path/to/sfu_dl:/sfu -w /sfu zhm-yolo:latest bash -lc"
DKFR="docker run --rm --gpus all -e SFU_ROOT=/sfu -v /path/to/sfu_dl:/sfu registry.cn-hangzhou.aliyuncs.com/zenghuimin/zhm_docker:py37-torch18 python"
DKSAM="docker run --rm --gpus all --shm-size=2g -e TQDM_DISABLE=1 -v /path/to/sfu_dl:/path/to/sfu_dl -w /path/to/sfu_dl sam2:2b90b9f"
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >>$LOG; }
for M in "$@"; do
  B=$(cat conv/best_$M.txt); IT=${B##*_it}; K=${CKPT:-/workspace/work_dirs/conv_$M/iter_$IT.pth}; O=/sfu/png_rest_conv/$M
  say "===== $M final, checkpoint iter_$IT ====="
  $DKML "set -e
    python /sfu/sfu_infer3.py /sfu/conv/$M.py $K --inroot /sfu/png_multi --outroot $O --seqs BasketballPass,BlowingBubbles,BQSquare,RaceHorsesD --qps 22,27,32,37,42,47 --nf 100 --chunk 5 --tile 0
    python /sfu/sfu_infer3.py /sfu/conv/$M.py $K --inroot /sfu/png_multi --outroot $O --seqs BasketballDrill,BQMall,PartyScene,RaceHorsesC,FourPeople,Johnny,KristenAndSara --qps 22,27,32,37,42,47 --nf 100 --chunk 5 --tile ${TILE_CE:-384} --ov 32" > conv/_final_inf_$M.out 2>&1 \
    || { say "$M INFER FAILED"; tail -3 conv/_final_inf_$M.out >>$LOG; continue; }
  say "$M infer done"
  python3 - $M <<'PY'
import json, sys, os; m = sys.argv[1]; R = '/path/to/sfu_dl'
S = "BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara".split()
json.dump([['c_%s_q%s_%s' % (m, q, s), '/sfu/png_rest_conv/%s/%s/q%s' % (m, s, q)] for s in S for q in '22 27 32 37 42 47'.split()],
          open(R + '/conv/_man_test_%s.json' % m, 'w'))
PY
  $DKDET "python /sfu/sfu_detect.py /sfu/conv/_man_test_$M.json /sfu/det_multi" > conv/_final_det_$M.out 2>&1
  say "$M YOLO done ($(ls det_multi/c_${M}_q*.json | wc -l)/66)"
done
# Faster R-CNN (unseen detector) and PSNR/SSIM for all converged models present
$DKFR /sfu/conv/frcnn_conv.py > conv/_final_frcnn.out 2>&1; say "FRCNN done"
python3 conv/psnr_conv.py > conv/_final_psnr.out 2>&1; say "PSNR done"
# SAM 2: GT-box segmentation, detect->segment, tracking vs clean, tracking vs GT
for t in seg dts track trackgt; do
  for s in $SEQS; do
    case $t in dts) $DKSAM python sam2_dts.py $s ;; trackgt) $DKSAM python sam2_track_gt.py $s ;; *) $DKSAM python sam2_eval.py $t $s ;; esac 2>&1 \
      | grep -E "^done|^skip|Error|Traceback" >>$LOG
  done
  say "SAM2 $t finished"
done
say "FINAL_DONE $*"
