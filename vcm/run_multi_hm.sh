#!/bin/bash
HM=/path/to/hm/TAppEncoder; CFG=/path/to/hm/cfg/encoder_lowdelay_main.cfg
cd /path/to/sfu_dl; mkdir -p png_multi hm_multi
echo "key,qp,bytes,kbps" > hm_multi/bitrate.csv
tail -n +2 seqs_dce.tsv | while IFS=$'\t' read key yuv W H fps nf labeldir labelpref; do
  echo "=== $key ($W x $H, $nf frames) ==="
  cdir=png_multi/$key/clean; mkdir -p $cdir
  ffmpeg -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i $yuv -frames:v $nf $cdir/%03d.png
  for QP in 22 27 32 37; do
    tag=${key}_q${QP}
    $HM -c $CFG -i $yuv -wdt $W -hgt $H -fr $fps -f $nf -q $QP --ReconFile=hm_multi/${tag}.yuv -b hm_multi/${tag}.bin > hm_multi/${tag}.log 2>&1
    bytes=$(stat -c%s hm_multi/${tag}.bin)
    kbps=$(python3 -c "print(f'{$bytes*8*$fps/$nf/1000:.3f}')")
    echo "$key,$QP,$bytes,$kbps" >> hm_multi/bitrate.csv
    odir=png_multi/$key/q${QP}; mkdir -p $odir
    ffmpeg -loglevel error -y -f rawvideo -pix_fmt yuv420p -s ${W}x${H} -i hm_multi/${tag}.yuv $odir/%03d.png
    rm -f hm_multi/${tag}.yuv
    echo "  $tag: kbps=$kbps"
  done
done
echo "ALL HM MULTI DONE"
