# Hậu xử lý video nén đa nhiệm cho thị giác máy (IconVSR + task loss)

Mã nguồn và kết quả của đồ án tốt nghiệp *"Nghiên cứu và phát triển phương pháp hậu xử lý video nén đa nhiệm cho các hệ thống thị giác máy"* (Trường Đại học Công nghệ, ĐHQGHN, 2026).

Video được nén bằng HEVC (HM 16.26, cấu hình Low-Delay). Sau bộ giải mã, mạng phục hồi video IconVSR làm tăng cường khung hình trước khi đưa vào mô hình máy. Mạng được huấn luyện bằng

    L = L_pix + λ · L_task,   L_task = ‖f(Ŷ) − f(Y)‖₁,   λ = 1

Trong đó `f` là YOLOv5s được đóng băng. Đầu ra so khớp là tensor dự đoán trước NMS. Bộ nén và bitstream giữ nguyên.

## Kết quả chính

Đánh giá trên SFU-HW-Objects, 11 chuỗi thuộc Class C, D, E. Chỉ số BD tính theo điểm, so với HM, ở QP 32–47. Mọi phương pháp được huấn luyện theo cùng một quy trình. Checkpoint được chọn trên tập kiểm định (khung 200–239). Mọi số liệu dưới đây đo trên tập kiểm thử.

| Tác vụ | Chỉ số | IconVSR (pixel) | TET | Shindo | **Đề xuất** |
|---|---|---|---|---|---|
| Phát hiện, YOLOv5s | BD-mAP | +0,687 | +0,135 | +1,939 | **+3,198** |
| Phát hiện, Faster R-CNN | BD-mAP | +0,032 | +2,347 | +1,339 | **+2,397** |
| Detect-then-segment (SAM 2) | BD-mask mAP | +0,588 | +0,605 | +2,118 | **+3,147** |
| Tracking, YOLOv5s | BD-MOTA | +0,924 | +0,829 | +2,072 | **+4,060** |
| Tracking, YOLOv5s | BD-IDF1 | +0,588 | −0,179 | +1,563 | **+2,954** |
| Tracking, Faster R-CNN | BD-IDF1 | −0,374 | **+4,037** | +3,098 | +1,762 |

Ở QP 47, mAP của YOLOv5s tăng từ 33,9% lên 41,2%.

Chi phí tính toán cho một khung 416×240 (file `results/flops.json`, `results/timing*.json`):

| | Tham số | GFLOPs/khung | ms/khung (GTX 1080 Ti) |
|---|---|---|---|
| IconVSR (Đề xuất và pixel) | 8,69M | 1805 | 266 |
| Shindo | 2,16M | 431 | 53 |
| TET (6 tile, mỗi tile 3×32×32) | 18,4K | < 0,01 | < 1 |

GFLOPs được đếm từ số phép nhân–cộng (MAC) của các lớp tích chập, quy đổi 1 MAC = 2 FLOP.

## Cấu trúc

```
pnp_vcve_patch/   bản vá cho PnP-VCVE (commit a2dc933) và các module tự định nghĩa (task loss YOLO, restorer)
vcm/              suy luận, phát hiện, mAP, PSNR/SSIM, SAM 2, các module crop/Shindo/TET
vcm/conv/         config huấn luyện (task1 = Đề xuất, pix, shindofa, tetqp), driver run.sh và final.sh, tính BD, FLOPs, thời gian
results/          kết quả gốc: BD-mAP và BD-rate theo chuỗi và Class (q4_shindo2.json), PSNR, SAM 2, MOT, thời gian, FLOPs
```

## Tái lập

1. Clone [PnP-VCVE](https://github.com/ZeldaM1/PnP-VCVE) tại commit `a2dc933`. Chạy `git apply pnp_vcve_patch/pnp_vcve.diff`, rồi chép `taskaware_defs.py` và `yolo_task_defs.py` vào thư mục gốc repo.
2. Clone [YOLOv5](https://github.com/ultralytics/yolov5) vào `PnP-VCVE/yolov5`. Code YOLOv5 dùng giấy phép AGPL nên không được đóng gói kèm.
3. Đặt `vcm/` làm thư mục dữ liệu (`/path/to/sfu_dl`). Thay các chuỗi `/path/to/PnP-VCVE` và `/path/to/sfu_dl` trong script bằng đường dẫn thực tế.
4. Mã hóa SFU-HW-Objects bằng HM 16.26 LD ở QP 22–47. Tách khung: 100–199 để huấn luyện, 200–239 để kiểm định, phần còn lại để kiểm thử. Script: `vcm/run_multi_hm.sh` + `vcm/encode_q4247.sh` (kiểm thử), `vcm/build_train_multi.sh` + `vcm/_encode_train_extraqp.sh` (huấn luyện), `vcm/build_val.sh` (kiểm định). Bitrate HM đã dùng: `vcm/hm_multi/bitrate.csv`.
5. Khởi tạo bằng `iconvsr_reds4` chính thức của OpenMMLab. Huấn luyện và chọn checkpoint: `bash vcm/conv/run.sh task1`. Lấy trung bình hai checkpoint tốt nhất trên tập kiểm định: `python vcm/conv/avg_ckpt.py task1avg_14_18.pth iter_14000.pth iter_18000.pth`. Đánh giá: `CKPT=.../task1avg_14_18.pth bash vcm/conv/final.sh task1avg`. Bảng BD: `python3 vcm/conv/q4_shindo2.py`.

Hướng dẫn chạy từng bước (chạy thử nhanh và chạy full, kèm kết quả mong đợi): [HUONG_DAN_CHAY.md](HUONG_DAN_CHAY.md).

Môi trường: Docker `zhm-yolo` (PyTorch 1.8, mmcv-full 1.6.0), SAM 2.1 Hiera-S, GPU 11 GB. Checkpoint không được đưa lên repo vì dung lượng khoảng 122 MB.
