HM=/path/to/hm/TAppEncoder; CFG=/path/to/hm/cfg/encoder_lowdelay_main.cfg
cd /path/to/sfu_dl
SKIP=100; N=100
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
for row in "${LIST[@]}"; do
  set -- $row; key=$1; yuv=$2; W=$3; H=$4; fps=$5
  # clean frames 100..199 -> reuse existing _tmp if present, else create
  ctmp=train_gt_multi/_tmp_$key
  if [ ! -d "$ctmp" ] || [ "$(ls $ctmp 2>/dev/null|wc -l)" -lt "$N" ]; then
    mkdir -p $ctmp
    ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i "$yuv" -vf "select=gte(n\,$SKIP)" -vframes $N -vsync 0 $ctmp/%03d.png </dev/null
  fi
  for QP in 22 32 42 47; do
    tag=${key}_q${QP}; lqd=train_lq_multi/${tag}; gtd=train_gt_multi/${tag}
    [ -d "$lqd" ] && [ "$(ls $lqd 2>/dev/null|wc -l)" -ge "$N" ] && { echo "  $tag exists, skip"; continue; }
    $HM -c $CFG -i "$yuv" -wdt $W -hgt $H -fr $fps -fs $SKIP -f $N -q $QP --ReconFile=/tmp/${tag}_tr.yuv -b /tmp/${tag}_tr.bin > /tmp/${tag}_tr.log 2>&1 </dev/null
    mkdir -p $lqd $gtd
    ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i /tmp/${tag}_tr.yuv $lqd/%03d.png </dev/null
    rm -f /tmp/${tag}_tr.yuv
    for p in $ctmp/*.png; do ln -sf ../_tmp_$key/$(basename $p) $gtd/$(basename $p); done
    echo "  $tag: lq=$(ls $lqd|wc -l)"
  done
  echo "=== $key done ==="
done
echo EXTRAQP_ENCODE_DONE
