# Hướng dẫn chạy lại đồ án trên server

> Trong repo này, thư mục `vcm/` tương ứng với thư mục dữ liệu `sfu_dl` khi chạy, và `pnp_vcve_patch/` được áp vào repo PnP-VCVE (xem README, mục Tái lập). Thay `/path/to/...` bằng đường dẫn thực tế.

Mở terminal và chạy khối này trước (cần chạy lại mỗi lần mở terminal mới):

```bash
cd /path/to/sfu_dl
REPO=/path/to/PnP-VCVE
ML="docker run --rm --gpus all -v $REPO:/workspace -v /path/to/sfu_dl:/sfu -e PYTHONPATH=/workspace:/sfu -w /workspace zhm-yolo:latest bash -lc"
DET="docker run --rm --gpus all -v $REPO:/src -v /path/to/sfu_dl:/sfu -w /sfu zhm-yolo:latest bash -lc"
mkdir -p _demo/hm _demo/png/BasketballPass/q37
```

---

## A. Chạy test nhanh (10 khung BasketballPass, QP 37)

Phần này chạy thử từng bước của đồ án ở quy mô nhỏ, mỗi bước dưới 30 giây. Mọi file ghi vào `_demo/`, không đụng vào kết quả thật.

**1. Mã hóa HEVC bằng HM 16.26 (Low-Delay)**

```bash
/path/to/hm/TAppEncoder -c /path/to/hm/cfg/encoder_lowdelay_main.cfg -i BasketballPass_416x240_50.yuv -wdt 416 -hgt 240 -fr 50 -f 10 -q 37 --ReconFile=_demo/hm/BasketballPass_q37.yuv -b _demo/hm/BasketballPass_q37.bin > _demo/hm/BasketballPass_q37.log 2>&1
```

```bash
ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 416x240 -i _demo/hm/BasketballPass_q37.yuv _demo/png/BasketballPass/q37/%03d.png
```

```bash
for i in 001 005 010; do cmp -s _demo/png/BasketballPass/q37/$i.png png_multi/BasketballPass/q37/$i.png && echo "$i giống hệt" || echo "$i khác"; done
```

Mong đợi: cả 3 dòng là `giống hệt`, tức ảnh khớp với dữ liệu kiểm thử của đồ án.

**2. Kiểm tra task loss (YOLO đóng băng, chế độ train)**

```bash
$ML "python /sfu/_dbg_mode.py" 2>&1 | grep -E "task_loss|output"
```

Mong đợi: `(2, 3, 16, 16, 85)` ở chế độ train và `(2, 1008, 85)` ở chế độ eval.

**3. Huấn luyện thử 20 vòng (config Đề xuất `conv/task1.py`)**

```bash
$ML "python tools/train.py /sfu/conv/task1.py --work-dir /sfu/_demo/wd --seed 0 --cfg-options total_iters=20 checkpoint_config.interval=20 log_config.interval=5" > _demo/train.out 2>&1
```

```bash
grep -E "Iter \[|Saving|Error" _demo/train.out
```

Mong đợi: lr 1e-5, khoảng 1 s/vòng, log in riêng `loss_pix` và `loss_task`.

**4. Chọn checkpoint và lấy trung bình 14k + 18k**

```bash
cat conv/val_task1.tsv conv/val_task1avg.tsv
```

```bash
$ML "python /sfu/conv/avg_ckpt.py /sfu/_demo/avg_check.pth work_dirs/conv_task1/iter_14000.pth work_dirs/conv_task1/iter_18000.pth"
```

```bash
$ML "python -c \"
import torch
a=torch.load('/sfu/_demo/avg_check.pth',map_location='cpu')['state_dict']; b=torch.load('/sfu/conv/ckpt/task1avg_14_18.pth',map_location='cpu')['state_dict']
print('giong het file da dung:', all(torch.equal(a[k],b[k]) for k in a))
print('tham so IconVSR: %.2fM' % (sum(v.numel() for k,v in a.items() if k.startswith('generator.'))/1e6))
\"" 2>&1 | grep -E "giong|tham so"
```

Mong đợi: val 56,689 (cao nhất), `True`, `8.69M`.

**5. Suy luận**

```bash
$ML "python /sfu/sfu_infer3.py /sfu/conv/task1.py /sfu/conv/ckpt/task1avg_14_18.pth --inroot /sfu/_demo/png --outroot /sfu/_demo/rest --seqs BasketballPass --qps 37 --nf 10 --chunk 5 --tile 0" 2>&1 | grep -E "done|DONE"
```

```bash
python3 -c "
import cv2, numpy as np
for i in ['001','005','010']:
    a=cv2.imread('_demo/rest/BasketballPass/q37/%s.png'%i).astype(int); b=cv2.imread('png_rest_conv/task1avg/BasketballPass/q37/%s.png'%i).astype(int)
    print(i, 'sai khac lon nhat =', np.abs(a-b).max())
"
```

Mong đợi: sai khác bằng `0` ở cả 3 khung, tức ảnh giống hệt ảnh trong đồ án.

**6. YOLOv5s phát hiện và tính mAP**

```bash
echo '[["demo_hm_BasketballPass_q37","/sfu/_demo/png/BasketballPass/q37"],["demo_task1avg_BasketballPass_q37","/sfu/_demo/rest/BasketballPass/q37"]]' > _demo/man.json
```

```bash
$DET "python /sfu/sfu_detect.py /sfu/_demo/man.json /sfu/_demo/det" 2>&1 | grep -E "^\[|DONE"
```

```bash
python3 _demo/map_demo.py BasketballPass 10 _demo/det/demo_hm_BasketballPass_q37.json _demo/det/demo_task1avg_BasketballPass_q37.json
```

Mong đợi: mAP@0.5 của HM là `70.00`, của Đề xuất là `85.00`.

**7. Tính lại các số chính (BD-mAP, BD-rate)**

```bash
python3 conv/q4_shindo2.py 2>/dev/null | grep -E "^=== |task1avg  avg|^SAM2 dts|^MOT yolo"
```

Mong đợi:
- BD-mAP: `+3.198` với YOLO, `+2.397` với FRCNN.
- BD-rate trung vị `-32.3%`.
- SAM 2 `+3.147`, MOTA `+4.060`.

---

## B. Chạy full (toàn bộ pipeline)

Phần này mất nhiều giờ và **ghi đè kết quả cũ**, chỉ chạy khi thật sự cần. Các bước chạy theo thứ tự:

| # | Bước | Lệnh | Thời gian |
|---|---|---|---|
| 1 | Mã hóa tập kiểm thử (khung 0–99, QP 22–47) | `bash run_multi_hm.sh` rồi `bash encode_q4247.sh` | vài giờ (CPU) |
| 2 | Tạo tập huấn luyện (khung 100–199) | `bash build_train_multi.sh` rồi `bash _encode_train_extraqp.sh` | vài giờ (CPU) |
| 3 | Tạo tập kiểm định (khung 200–239, QP 32/42) | `bash build_val.sh` | khoảng 1 giờ |
| 4 | Huấn luyện và chọn checkpoint theo val | `bash conv/run.sh task1` | khoảng 6 giờ |
| 5 | Trung bình 2 checkpoint tốt nhất | `$ML "python /sfu/conv/avg_ckpt.py /sfu/conv/ckpt/task1avg_14_18.pth work_dirs/conv_task1/iter_14000.pth work_dirs/conv_task1/iter_18000.pth"` | vài giây |
| 6 | Kiểm thử: suy luận, YOLO, Faster R-CNN, PSNR, SAM 2 | `echo conv_task1avg_itavg > conv/best_task1avg.txt; CKPT=/sfu/conv/ckpt/task1avg_14_18.pth bash conv/final.sh task1avg` | nhiều giờ |
| 7 | Tracking (YOLOv5s, rồi Faster R-CNN) | `python3 conv/mot_eval.py` rồi `python3 conv/mot_eval.py frcnn` | — |
| 8 | Bảng BD-mAP / BD-rate | `python3 conv/q4_shindo2.py` | 15 giây |

Log của từng bước nằm ở các file sau:
- Huấn luyện: `conv/run.log`
- Lịch sử chấm val: `conv/val_task1.tsv`
- Kiểm thử: `conv/final.log`
