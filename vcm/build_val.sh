#!/bin/bash
# Held-out VALIDATION set for convergence / checkpoint selection: frames 200..239 of each sequence
# (test = 0..99, train = 100..199 -> no overlap), HM 16.26 LD at QP 32 and 42 (QPs not used for training).
HM=/path/to/hm/TAppEncoder; CFG=/path/to/hm/cfg/encoder_lowdelay_main.cfg
cd /path/to/sfu_dl
SKIP=200; N=40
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
mkdir -p val_multi hm_val
enc(){ key=$1; yuv=$2; W=$3; H=$4; fps=$5; QP=$6; tag=${key}_q${QP}
  $HM -c $CFG -i "$yuv" -wdt $W -hgt $H -fr $fps -fs $SKIP -f $N -q $QP --ReconFile=hm_val/${tag}.yuv -b hm_val/${tag}.bin > hm_val/${tag}.log 2>&1 </dev/null
  mkdir -p val_multi/$key/q$QP
  ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i hm_val/${tag}.yuv val_multi/$key/q$QP/%03d.png </dev/null
  rm -f hm_val/${tag}.yuv; echo "$tag $(ls val_multi/$key/q$QP | wc -l)"; }
for row in "${LIST[@]}"; do
  set -- $row; mkdir -p val_multi/$1/clean
  ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${3}x${4} -i "$2" -vf "select=gte(n\,$SKIP)" -vframes $N -vsync 0 val_multi/$1/clean/%03d.png </dev/null
  for QP in 32 42; do enc $row $QP & done
done
wait; echo BUILD_VAL_DONE
