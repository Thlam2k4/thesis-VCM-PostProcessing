# Demo: mAP@0.5 (YOLOv5s) trên N khung đầu của 1 chuỗi, dùng đúng hàm mAP của đồ án (sfu_map_multi.py).
# usage: python3 _demo/map_demo.py SEQ N det1.json [det2.json ...]
import sys, json
ROOT = '/path/to/sfu_dl'
exec(open(ROOT + '/sfu_map_multi.py').read().split('# bitrate')[0])      # SEQ, gt_for, mapc
seq, n = sys.argv[1], int(sys.argv[2])
gt = {k: v for k, v in gt_for(seq).items() if int(k) <= n}
cls = sorted({b[4] for v in gt.values() for b in v})
print('GT: %d khung, %d hộp, lớp %s' % (len(gt), sum(len(v) for v in gt.values()), cls))
for p in sys.argv[3:]:
    d = {k: v for k, v in json.load(open(p)).items() if k in gt}
    print('%-60s mAP@0.5 = %.2f' % (p.split('/')[-1], mapc(gt, d, 0.5, cls) * 100))
