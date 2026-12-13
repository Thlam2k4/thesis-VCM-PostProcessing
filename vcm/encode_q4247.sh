#!/bin/bash
HM=/path/to/hm/TAppEncoder; CFG=/path/to/hm/cfg/encoder_lowdelay_main.cfg
cd /path/to/sfu_dl
LIST=(
"BasketballPass BasketballPass_416x240_50.yuv 416 240 50 100"
"BlowingBubbles BlowingBubbles_416x240_50.yuv 416 240 50 100"
"BQSquare BQSquare_416x240_60.yuv 416 240 60 100"
"RaceHorsesD RaceHorses_416x240_30.yuv 416 240 30 100"
"BasketballDrill BasketballDrill_832x480_50.yuv 832 480 50 100"
"BQMall BQMall_832x480_60.yuv 832 480 60 100"
"PartyScene PartyScene_832x480_50.yuv 832 480 50 100"
"RaceHorsesC RaceHorses_832x480_30.yuv 832 480 30 100"
"FourPeople FourPeople_1280x720_60.yuv 1280 720 60 64"
"Johnny Johnny_1280x720_60.yuv 1280 720 60 64"
"KristenAndSara KristenAndSara_1280x720_60.yuv 1280 720 60 64"
)
for row in "${LIST[@]}"; do
  set -- $row; key=$1;yuv=$2;W=$3;H=$4;fps=$5;nf=$6
  for QP in 42 47; do
    [ "$(ls png_multi/$key/q${QP} 2>/dev/null|wc -l)" = "$nf" ] && { echo "skip $key q$QP"; continue; }
    t=${key}_q${QP}
    $HM -c $CFG -i "$yuv" -wdt $W -hgt $H -fr $fps -f $nf -q $QP --ReconFile=hm_multi/${t}.yuv -b hm_multi/${t}.bin > hm_multi/${t}.log 2>&1 </dev/null
    b=$(stat -c%s hm_multi/${t}.bin); kb=$(python3 -c "print(f'{$b*8*$fps/$nf/1000:.3f}')")
    grep -qE "^$key,$QP," hm_multi/bitrate.csv || echo "$key,$QP,$b,$kb" >> hm_multi/bitrate.csv
    mkdir -p png_multi/$key/q${QP}; ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i hm_multi/${t}.yuv png_multi/$key/q${QP}/%03d.png </dev/null; rm -f hm_multi/${t}.yuv
    echo "  $t kbps=$kb"
  done
done
echo "ENCODE Q4247 DONE"
