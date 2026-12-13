#!/bin/bash
# Build in-domain multi-sequence training data: frames 100..199 (held out from test 0..99)
HM=/path/to/hm/TAppEncoder; CFG=/path/to/hm/cfg/encoder_lowdelay_main.cfg
cd /path/to/sfu_dl
SKIP=100; N=100   # train frames [100,200)
# key yuv W H fps
LIST=(
"BasketballPass BasketballPass_416x240_50.yuv 416 240 50"
"BlowingBubbles BlowingBubbles_416x240_50.yuv 416 240 50"
"BQSquare BQSquare_416x240_60.yuv 416 240 60"
"RaceHorsesD RaceHorses_416x240_30.yuv 416 240 30"
"BasketballDrill BasketballDrill_832x480_50.yuv 832 480 50"
"BQMall BQMall_832x480_60.yuv 832 480 60"
"PartyScene PartyScene_832x480_50.yuv 832 480 50"
"RaceHorsesC RaceHorses_832x480_30.yuv 832 480 30"
"FourPeople FourPeople_1280x720_60.yuv 1280 720 60"
"Johnny Johnny_1280x720_60.yuv 1280 720 60"
"KristenAndSara KristenAndSara_1280x720_60.yuv 1280 720 60"
)
mkdir -p train_lq_multi train_gt_multi hm_tr
for row in "${LIST[@]}"; do
  set -- $row; key=$1; yuv=$2; W=$3; H=$4; fps=$5
  echo "=== TRAIN DATA $key ($W x $H) ==="
  # clean frames 100..199 -> tmp then rename to 001..100
  ctmp=train_gt_multi/_tmp_$key; mkdir -p $ctmp
  ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i "$yuv" -vf "select=gte(n\,$SKIP)" -vframes $N -vsync 0 $ctmp/%03d.png </dev/null
  for QP in 27 37; do
    tag=${key}_q${QP}
    $HM -c $CFG -i "$yuv" -wdt $W -hgt $H -fr $fps -fs $SKIP -f $N -q $QP --ReconFile=hm_tr/${tag}.yuv -b hm_tr/${tag}.bin > hm_tr/${tag}.log 2>&1 </dev/null
    lqd=train_lq_multi/${tag}; gtd=train_gt_multi/${tag}; mkdir -p $lqd $gtd
    ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i hm_tr/${tag}.yuv $lqd/%03d.png </dev/null
    rm -f hm_tr/${tag}.yuv
    # gt = same clean frames (symlink)
    for p in $ctmp/*.png; do ln -sf ../_tmp_$key/$(basename $p) $gtd/$(basename $p); done
    echo "  $tag: lq=$(ls $lqd|wc -l) gt=$(ls $gtd|wc -l)"
  done
done
echo "BUILD TRAIN MULTI DONE"
