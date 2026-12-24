# Character LoRA Training System (Google Colab -> Draw Things Mac mini 32GB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhdat91197/character-lora-colab-drawthings/blob/main/notebooks/Character_LoRA_Colab_Pipeline.ipynb)

Hệ thống huấn luyện **Character LoRA siêu chân thực** chạy trên **Google Colab** (tối ưu sẵn cho **Colab Free T4 15GB**, tự động mở rộng cho L4/A100), xuất file `.safetensors` kiểm định tương thích trực tiếp với **Draw Things** trên **Mac mini Apple Silicon 32GB RAM, SSD 512GB** cho sản xuất hình ảnh chân thực và keyframe video AI.

## Kiến trúc 5 Giai đoạn

| Giai đoạn | Module | Chức năng chính |
|---|---|---|
| **1. Environment** | `src/charlora/stage1_env.py` | Kiểm tra GPU, CUDA, VRAM, BF16, RAM, ổ đĩa, Python/PyTorch; chọn `kohya-ss/sd-scripts` (`main`); tự động tối ưu tài nguyên theo GPU thực tế (T4/L4/A100) mà không tự ý nâng cấp gói trả phí. |
| **2. Dataset** | `src/charlora/stage2_dataset.py` | Quét thư mục Google Drive ở chế độ **chỉ đọc 100%** (không bao giờ xóa/sửa ảnh gốc); phát hiện ảnh lỗi/mờ/thiếu phân giải/trùng lặp (`pHash`+`dHash`); đo đồng nhất khuôn mặt & góc mặt 3D bằng **InsightFace ArcFace** cục bộ; phân tích đa dạng góc mặt/biểu cảm/tư thế/ánh sáng/trang phục; tự động caption cục bộ bằng **Florence-2** trên GPU Colab (không gửi ảnh ra ngoài); thiết lập trigger word an toàn và xuất báo cáo chất lượng dataset. |
| **3. Training** | `src/charlora/stage3_training.py` | Hỗ trợ **SDXL** (ưu tiên mặc định cho lần chạy đầu với `sd_xl_base_1.0` + `sdxl-vae-fp16-fix`) và **FLUX.1**; tự động đề xuất Rank, Alpha, Learning Rate, Batch Size, Steps; **cổng xác nhận cấu hình bắt buộc** (`CONFIRM_TRAINING = True` + SHA-256 hash); lưu checkpoint + optimizer state định kỳ lên Drive hỗ trợ **auto-resume**; log loss & GPU telemetry + phát hiện **overfitting / underfitting / NaN**. |
| **4. Quality Control** | `src/charlora/stage4_qc.py` | Tạo ảnh kiểm thử với seed cố định theo 6 trục (Chân dung chuẩn, Đổi trang phục, Đổi biểu cảm, Góc máy 3/4, Đổi bối cảnh, Ánh sáng điện ảnh); chấm điểm đồng nhất khuôn mặt (ArcFace) + độ linh hoạt bám prompt (OpenCLIP + đa dạng cảnh) + chất lượng tự nhiên; xuất contact sheet so sánh và đề xuất checkpoint tốt nhất kèm giải thích. |
| **5. Export** | `src/charlora/stage5_export.py` | Kiểm định sâu file `.safetensors` (định dạng key Kohya SDXL/FLUX, dtype, Rank, 0 NaN/Inf, chống dead zero-weight LoRA); xuất gói bàn giao gồm `.safetensors`, `DRAW_THINGS_MAC_MINI_GUIDE.md`, `export_metadata.json`, `test_prompts_pack.md`/`.json` và `TRAINING_REPORT.md`. |

## Khởi chạy nhanh trên Google Colab (1-Click)

1. Chuẩn bị 15–35 ảnh chân thực, đa dạng góc mặt/biểu cảm/trang phục/ánh sáng của nhân vật vào một thư mục trên Google Drive (ví dụ: `MyDrive/CharacterLoRA/raw_datasets/linh_studio`).
2. Nhấn nút **Open In Colab** ở đầu trang.
3. Trong Colab, chọn **Runtime -> Change runtime type -> T4 GPU** (gói miễn phí đã đủ chạy SDXL mượt).
4. Điền Form ở **Bước 0**, chạy lần lượt **Giai đoạn 1 -> Giai đoạn 2 -> Bước 3.1**.
5. Đọc báo cáo chất lượng dataset và bảng đề xuất cấu hình. Chỉ khi hài lòng, đổi `CONFIRM_TRAINING = True` ở **Bước 3.2** để bắt đầu huấn luyện (nếu Colab ngắt kết nối giữa chừng, chạy lại cell 3.2 để tự động resume từ Google Drive).
6. Chạy **Giai đoạn 4** để chọn checkpoint tối ưu và **Giai đoạn 5** để xuất file `.safetensors` kèm hướng dẫn import vào **Draw Things** trên Mac mini 32GB.

## Kiểm thử cục bộ (Developer / CI)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```
