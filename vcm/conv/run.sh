#!/bin/bash
# Train-to-convergence driver. usage: conv/run.sh MODEL [MODEL ...]   (MODEL in pix task oare oaresam)
# Each model is trained in 4k-iteration chunks (resume), checkpoints every 2k; every checkpoint is evaluated on the
# held-out validation set (frames 200-239, QP 32/42, YOLOv5s mAP@0.5). Stop rule: >= MIN_IT iterations and the
# best validation mAP has not improved by >= DELTA points in the last PATIENCE evaluations, or MAX_IT reached.
cd /path/to/sfu_dl
CHUNK=4000; CKPT_INT=2000; MIN_IT=8000; MAX_IT=40000; PATIENCE=3; DELTA=0.2
REPO=/path/to/PnP-VCVE
LOG=/path/to/sfu_dl/conv/run.log
SEQS_D=BasketballPass,BlowingBubbles,BQSquare,RaceHorsesD
SEQS_CE=BasketballDrill,BQMall,PartyScene,RaceHorsesC,FourPeople,Johnny,KristenAndSara
ALL="BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara"
DKML="docker run --rm --gpus all -v $REPO:/workspace -v /path/to/sfu_dl:/sfu -e PYTHONPATH=/workspace:/sfu -w /workspace zhm-yolo:latest bash -lc"
DKDET="docker run --rm --gpus all -v $REPO:/src -v /path/to/sfu_dl:/sfu -w /sfu zhm-yolo:latest bash -lc"
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >>$LOG; }
mkdir -p det_val val_rest

detect_val(){   # $1 = condition name, $2 = root holding {seq}/q{qp}
  python3 - "$1" "$2" <<'PY'
import json, sys; c, r = sys.argv[1], sys.argv[2]
S = "BasketballPass BlowingBubbles BQSquare RaceHorsesD BasketballDrill BQMall PartyScene RaceHorsesC FourPeople Johnny KristenAndSara".split()
json.dump([['%s_%s_q%s' % (c, s, q), '%s/%s/q%s' % (r, s, q)] for s in S for q in ('32', '42')], open('/path/to/sfu_dl/conv/_man_%s.json' % c, 'w'))
PY
  $DKDET "python /sfu/sfu_detect.py /sfu/conv/_man_$1.json /sfu/det_val" > conv/_det_$1.out 2>&1
  python3 conv/val_map.py $1
}

[ -f conv/val_hm.json ] || { say "HM val: $(detect_val hm /sfu/val_multi)"; }
if [ ! -f conv/val_init.json ]; then     # iteration 0 = official IconVSR REDS4 weights, no SFU fine-tuning
  $DKML "set -e
    python /sfu/sfu_infer3.py /sfu/conv/pix.py /sfu/pretrained/iconvsr_reds4.pth --inroot /sfu/val_multi --outroot /sfu/val_rest/init --seqs $SEQS_D --qps 32,42 --nf 40 --chunk 5 --tile 0
    python /sfu/sfu_infer3.py /sfu/conv/pix.py /sfu/pretrained/iconvsr_reds4.pth --inroot /sfu/val_multi --outroot /sfu/val_rest/init --seqs $SEQS_CE --qps 32,42 --nf 40 --chunk 5 --tile ${TILE_CE:-384} --ov 32" > conv/_inf_init.out 2>&1
  say "init (IconVSR REDS4, no fine-tune) val: $(detect_val init /sfu/val_rest/init)"; $DKDET "rm -rf /sfu/val_rest/init"
fi

for M in "$@"; do
  WD=$REPO/work_dirs/conv_$M; TSV=conv/val_$M.tsv; touch $TSV
  say "===== $M start ====="
  while true; do
    LAST=$(ls $WD/iter_*.pth 2>/dev/null | sed 's/.*iter_//; s/.pth//' | sort -n | tail -1); LAST=${LAST:-0}
    for IT in $(ls $WD/iter_*.pth 2>/dev/null | sed 's/.*iter_//; s/.pth//' | sort -n); do
    # evaluate any checkpoint not yet validated
    if ! grep -q "^conv_${M}_it${IT}	" $TSV; then
      O=/sfu/val_rest/$M/it$IT
      $DKML "set -e
        python /sfu/sfu_infer3.py /sfu/conv/$M.py /workspace/work_dirs/conv_$M/iter_$IT.pth --inroot /sfu/val_multi --outroot $O --seqs $SEQS_D --qps 32,42 --nf 40 --chunk 5 --tile 0
        python /sfu/sfu_infer3.py /sfu/conv/$M.py /workspace/work_dirs/conv_$M/iter_$IT.pth --inroot /sfu/val_multi --outroot $O --seqs $SEQS_CE --qps 32,42 --nf 40 --chunk 5 --tile ${TILE_CE:-384} --ov 32" > conv/_inf_$M.out 2>&1 \
        || { say "$M it$IT VAL INFER FAILED"; tail -3 conv/_inf_$M.out >>$LOG; exit 1; }
      R=$(detect_val conv_${M}_it$IT $O); echo "$R" >> $TSV
      $DKDET "rm -rf /sfu/val_rest/$M/it$IT"      # keep dets, drop images
      say "$M it$IT val mAP: $(echo "$R" | cut -f2)"
    fi
    done
    # stop rule
    STOP=$(python3 - $TSV $LAST $MIN_IT $MAX_IT $PATIENCE $DELTA <<'PY'
import sys; f, last, mn, mx, pat, d = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
v = [float(l.split('\t')[1]) for l in open(f) if l.strip()]
if last >= mx: print('max'); sys.exit()
if last < mn or len(v) <= pat: print(''); sys.exit()
print('plateau' if max(v[-pat:]) < max(v[:-pat]) + d else '')
PY
)
    if [ -n "$STOP" ]; then
      BEST=$(sort -t$'\t' -k2 -gr $TSV | head -1 | cut -f1)
      say "===== $M STOP ($STOP) at it$LAST; best on val = $BEST ====="; echo "$BEST" > conv/best_$M.txt; break
    fi
    # train next chunk
    T=$((LAST + CHUNK)); RES=""; [ "$LAST" -gt 0 ] && RES="--resume-from /workspace/work_dirs/conv_$M/iter_$LAST.pth"
    say "$M train -> $T"
    $DKML "python tools/train.py /sfu/conv/$M.py --work-dir /workspace/work_dirs/conv_$M --seed 0 $RES --cfg-options total_iters=$T checkpoint_config.interval=$CKPT_INT" > conv/_train_${M}_$T.out 2>&1
    [ -f $WD/iter_$T.pth ] || { say "$M TRAIN FAILED at $T"; grep -E "Error|Traceback" conv/_train_${M}_$T.out | tail -3 >>$LOG; exit 1; }
    say "$M it$T trained: $(grep "Iter \[$T/" conv/_train_${M}_$T.out | grep -o 'loss_pix.*')"
  done
done
say "ALL_CONV_DONE $*"
