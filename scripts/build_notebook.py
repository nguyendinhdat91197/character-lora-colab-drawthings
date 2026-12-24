"""Generate and validate the 5-stage Google Colab Master Notebook."""

from __future__ import annotations

import ast
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_OWNER = "nguyendinhdat91197"
REPO_NAME = "character-lora-colab-drawthings"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            f"""# Character LoRA Training Studio — Google Colab -> Draw Things (Mac mini 32GB)

Hệ thống huấn luyện **Character LoRA siêu chân thực** phục vụ sản xuất ảnh & keyframe video AI trên **Google Colab** (tối ưu sẵn cho **Colab Free T4 15GB**, tự động mở rộng khi có L4/A100), xuất chuẩn `.safetensors` tương thích trực tiếp **Draw Things (Mac mini 32GB RAM, SSD 512GB)**.

### Nguyên tắc vận hành bắt buộc
1. **Không tự ý nâng cấp gói / dùng GPU trả phí** — chỉ tối ưu theo GPU thực tế đang gắn.
2. **Dataset gốc chỉ đọc (100% read-only)** — hệ thống chỉ copy ảnh đạt chuẩn sang thư mục staging trên Drive, không bao giờ xóa hoặc sửa ảnh gốc.
3. **100% xử lý nội bộ trên Colab** — kiểm tra khuôn mặt (`InsightFace ArcFace`) và auto-caption (`Florence-2` / `BLIP`) chạy cục bộ, **không gửi ảnh ra bất kỳ dịch vụ bên ngoài nào**.
4. **Cổng xác nhận cấu hình bắt buộc** — không tự động chạy training cho đến khi bạn kiểm tra báo cáo và đặt `CONFIRM_TRAINING = True`.
5. **Chống gián đoạn Colab** — mọi báo cáo, trạng thái (`run_state.json`) và checkpoint + optimizer state (`--save_state`) được lưu trực tiếp lên Google Drive để resume ngay sau khi reconnect.
"""
        ),
        new_markdown_cell(
            """## Bước 0: Tham số dự án (Colab Form) & Kết nối Google Drive
Điền thông tin nhân vật và đường dẫn thư mục ảnh gốc trên Google Drive. Bạn có thể tái sử dụng notebook này cho nhiều nhân vật chỉ bằng cách đổi `CHARACTER_NAME`, `TRIGGER_WORD` và `RAW_DATASET_DIR`."""
        ),
        new_code_cell(
            f"""#@title 0.1 Cấu hình tham số nhân vật & kết nối Google Drive
import importlib
import os
import shutil
import sys
import subprocess
from pathlib import Path

CHARACTER_NAME = "linh_studio" #@param {{type:"string"}}
TRIGGER_WORD = "ohwx_linh" #@param {{type:"string"}}
CLASS_WORD = "woman" #@param ["woman", "man", "person"]
ARCHITECTURE = "sdxl" #@param ["sdxl", "flux"]
RAW_DATASET_DIR = "/content/drive/MyDrive/CharacterLoRA/raw_datasets/linh_studio" #@param {{type:"string"}}
DRIVE_WORKSPACE_ROOT = "/content/drive/MyDrive/CharacterLoRA/runs" #@param {{type:"string"}}
CAPTION_BACKEND = "florence2" #@param ["florence2", "blip", "auto", "heuristic"]
REPO_URL = "{REPO_URL}" #@param {{type:"string"}}

# Mount Google Drive an toàn (tự dọn thư mục cục bộ lỗi nếu /content/drive chưa mount nhưng có file sót)
if "google.colab" in sys.modules or Path("/content").exists():
    from google.colab import drive
    mount_point = Path("/content/drive")
    if not os.path.ismount(str(mount_point)):
        if mount_point.exists() and any(mount_point.iterdir()):
            shutil.rmtree(mount_point)
        drive.mount(str(mount_point), force_remount=True)
    assert (mount_point / "MyDrive").exists(), "Mount Google Drive thất bại — hãy cấp quyền Drive và chạy lại cell này."

WORKSPACE_DIR = Path(DRIVE_WORKSPACE_ROOT) / f"{{CHARACTER_NAME}}_{{ARCHITECTURE}}"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

# Clone hoặc cập nhật pipeline repo và nạp trực tiếp vào sys.path ngay trong cùng cell
PIPELINE_DIR = Path("/content/character-lora-colab-drawthings")
if not PIPELINE_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PIPELINE_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(PIPELINE_DIR), "pull", "--ff-only"], check=False)

subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "-e", str(PIPELINE_DIR)], check=True)
src_dir = str(PIPELINE_DIR / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()

from charlora.state import StateManager

state_mgr = StateManager(WORKSPACE_DIR)
run_state = state_mgr.load_or_create(
    run_id=WORKSPACE_DIR.name,
    character_name=CHARACTER_NAME,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    architecture=ARCHITECTURE,
    raw_dataset_dir=RAW_DATASET_DIR,
)
print(f"Workspace (Google Drive): {{WORKSPACE_DIR}}")
print(f"Raw Dataset (Read-Only):  {{RAW_DATASET_DIR}}")
print("Trạng thái các giai đoạn hiện tại:")
for k, v in run_state.stages.items():
    print(f"  - {{k}}: {{v.status}}")
"""
        ),
        new_markdown_cell(
            """---
## Giai đoạn 1: Environment — Kiểm tra phần cứng, cài đặt `kohya-ss/sd-scripts` & tối ưu GPU
Kiểm tra GPU, CUDA, VRAM, RAM, ổ đĩa, Python/PyTorch; cài đặt `kohya-ss/sd-scripts` (giữ nguyên PyTorch CUDA gốc của Colab để tránh xung đột wheel) và tạo hồ sơ tối ưu theo GPU thực tế."""
        ),
        new_code_cell(
            """#@title 1.1 Kiểm tra GPU/CUDA/VRAM/RAM/Disk & cài đặt dependencies chính thức
import subprocess
from IPython.display import Markdown, display
from charlora.stage1_env import (
    FRAMEWORK_SPEC,
    build_colab_setup_commands,
    inspect_environment,
    render_environment_markdown,
    save_environment_report,
    select_gpu_profile,
)

state_mgr.mark_stage_started(run_state, "stage1_env")

env_before = inspect_environment(local_work_path="/content" if Path("/content").exists() else ".")
print(f"GPU phát hiện: {env_before.gpu.name} | VRAM: {env_before.gpu.vram_total_gb:.2f} GB | Tier: {env_before.gpu.tier}")
print(f"Python: {env_before.python_version} | PyTorch: {env_before.pytorch_version} (CUDA {env_before.pytorch_cuda_version})")

INSTALL_DEPENDENCIES = True #@param {type:"boolean"}
SD_SCRIPTS_DIR = "/content/sd-scripts"

if INSTALL_DEPENDENCIES:
    for cmd in build_colab_setup_commands(sd_scripts_dir=SD_SCRIPTS_DIR):
        print(f"\\n>>> Running: {cmd}")
        subprocess.run(cmd, shell=True, check=True)

env_report = inspect_environment(local_work_path="/content" if Path("/content").exists() else ".")
sdxl_profile = select_gpu_profile(env_report, "sdxl")
flux_profile = select_gpu_profile(env_report, "flux")
active_profile = sdxl_profile if ARCHITECTURE == "sdxl" else flux_profile

json_p, md_p = save_environment_report(WORKSPACE_DIR, env_report, sdxl_profile, flux_profile)
state_mgr.mark_stage_completed(
    run_state,
    "stage1_env",
    summary={
        "gpu_name": env_report.gpu.name,
        "gpu_tier": env_report.gpu.tier,
        "vram_total_gb": env_report.gpu.vram_total_gb,
        "supports_bf16": env_report.gpu.supports_bf16,
        "framework": FRAMEWORK_SPEC["name"],
        "selected_profile": active_profile.to_dict(),
    },
)
display(Markdown(render_environment_markdown(env_report, sdxl_profile, flux_profile)))
"""
        ),
        new_markdown_cell(
            """---
## Giai đoạn 2: Dataset — Kiểm định ảnh, độ đồng nhất khuôn mặt, đa dạng & Auto-Caption cục bộ
- Quét toàn bộ thư mục gốc ở chế độ **chỉ đọc**.
- Lọc ảnh lỗi, độ phân giải thấp, ảnh mờ, cháy sáng, ảnh trùng lặp (`pHash` + `dHash`).
- Đo độ đồng nhất khuôn mặt & góc mặt 3D (`yaw/pitch/roll`) cục bộ bằng **InsightFace ArcFace (`buffalo_l`)**.
- Tự động tạo caption cục bộ bằng **Florence-2** trên GPU Colab (không gửi ảnh ra ngoài), gắn `<TRIGGER_WORD> <CLASS_WORD>`.
- Copy ảnh đạt chuẩn + file `.txt` sang thư mục `dataset_staged` và xuất **Báo cáo chất lượng Dataset**."""
        ),
        new_code_cell(
            """#@title 2.1 Chạy kiểm định Dataset & Auto-Caption cục bộ (Dataset gốc được bảo vệ 100%)
from IPython.display import Markdown, display
from charlora.stage2_dataset import audit_and_stage_dataset, render_dataset_report_markdown

MIN_RESOLUTION = 512 #@param {type:"integer"}
OPTIMAL_RESOLUTION = 1024 #@param {type:"integer"}
MIN_BLUR_SCORE = 35.0 #@param {type:"number"}
DUPLICATE_HAMMING_THRESHOLD = 6 #@param {type:"integer"}
MIN_FACE_SIMILARITY = 0.45 #@param {type:"number"}

state_mgr.mark_stage_started(run_state, "stage2_dataset")

dataset_report = audit_and_stage_dataset(
    raw_dataset_dir=RAW_DATASET_DIR,
    workspace_dir=WORKSPACE_DIR,
    character_name=CHARACTER_NAME,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    caption_backend=CAPTION_BACKEND,
    use_gpu_for_face=env_report.gpu.available,
    min_resolution=MIN_RESOLUTION,
    optimal_resolution=OPTIMAL_RESOLUTION,
    min_blur_score=MIN_BLUR_SCORE,
    duplicate_hamming_threshold=DUPLICATE_HAMMING_THRESHOLD,
    min_face_cosine_similarity=MIN_FACE_SIMILARITY,
    on_progress=lambda msg: print(msg),
)

state_mgr.mark_stage_completed(
    run_state,
    "stage2_dataset",
    summary={
        "total_scanned": dataset_report.total_files_scanned,
        "approved_count": dataset_report.approved_count,
        "duplicate_count": dataset_report.duplicate_count,
        "rejected_count": dataset_report.rejected_count,
        "mean_face_similarity": dataset_report.mean_face_similarity,
        "readiness_score": dataset_report.readiness_score,
        "readiness_grade": dataset_report.readiness_grade,
        "staged_dir": dataset_report.staged_dataset_dir,
    },
)
display(Markdown(render_dataset_report_markdown(dataset_report)))
"""
        ),
        new_markdown_cell(
            """---
## Giai đoạn 3: Training — Đề xuất cấu hình, Cổng Xác Nhận & Huấn luyện hỗ trợ Resume
### Bước 3.1: Sinh cấu hình đề xuất (CHƯA huấn luyện)
Tự động đề xuất Rank, Alpha, Learning Rate, Batch Size, Steps, tối ưu VRAM và lịch lưu checkpoint vào Drive. Bạn có thể tinh chỉnh các tham số override nếu cần."""
        ),
        new_code_cell(
            """#@title 3.1 Sinh đề xuất cấu hình huấn luyện (KHÔNG tự động chạy train)
from IPython.display import Markdown, display
from charlora.stage3_training import (
    recommend_training_config,
    render_training_config_markdown,
    save_proposed_training_config,
)

# Để trống để dùng mặc định chính thức:
# - SDXL: stabilityai/stable-diffusion-xl-base-1.0 + madebyollin/sdxl-vae-fp16-fix
# - FLUX: black-forest-labs/FLUX.1-dev (cần HF_TOKEN nếu repo gated)
BASE_MODEL_OVERRIDE = "" #@param {type:"string"}
VAE_OVERRIDE = "" #@param {type:"string"}
FLUX_CLIP_L_PATH = "" #@param {type:"string"}
FLUX_T5XXL_PATH = "" #@param {type:"string"}
OVERRIDE_RANK = 0 #@param {type:"integer"}
OVERRIDE_ALPHA = 0 #@param {type:"integer"}
OVERRIDE_LR = 0.0 #@param {type:"number"}
OVERRIDE_MAX_STEPS = 0 #@param {type:"integer"}
OVERRIDE_SAVE_EVERY = 0 #@param {type:"integer"}

training_config = recommend_training_config(
    character_name=CHARACTER_NAME,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    approved_image_count=dataset_report.approved_count,
    dataset_readiness_score=dataset_report.readiness_score,
    gpu_profile=active_profile,
    workspace_dir=WORKSPACE_DIR,
    base_model_path=BASE_MODEL_OVERRIDE or None,
    vae_path=VAE_OVERRIDE or None,
    clip_l_path=FLUX_CLIP_L_PATH or None,
    t5xxl_path=FLUX_T5XXL_PATH or None,
)

if OVERRIDE_RANK > 0:
    training_config.network_dim = OVERRIDE_RANK
if OVERRIDE_ALPHA > 0:
    training_config.network_alpha = OVERRIDE_ALPHA
if OVERRIDE_LR > 0:
    training_config.learning_rate = OVERRIDE_LR
if OVERRIDE_MAX_STEPS > 0:
    training_config.max_train_steps = OVERRIDE_MAX_STEPS
if OVERRIDE_SAVE_EVERY > 0:
    training_config.save_every_n_steps = OVERRIDE_SAVE_EVERY

cfg_json_path, dataset_toml_path, cfg_md_path = save_proposed_training_config(training_config, WORKSPACE_DIR)
display(Markdown(render_training_config_markdown(training_config)))
print(f"Đã lưu cấu hình đề xuất tại: {cfg_json_path}")
print(f"Đã lưu Kohya dataset TOML tại: {dataset_toml_path}")
"""
        ),
        new_code_cell(
            """#@title 3.2 CỔNG XÁC NHẬN & Bắt đầu / Resume huấn luyện
from IPython.display import Image as IPyImage, Markdown, display
from charlora.stage3_training import (
    analyze_training_health,
    confirm_training_config,
    load_metrics_jsonl,
    run_training,
)

# ĐỔI THÀNH True SAU KHI ĐÃ XEM KỸ BẢNG CẤU HÌNH Ở CELL 3.1
CONFIRM_TRAINING = False #@param {type:"boolean"}
AUTO_RESUME_FROM_DRIVE = True #@param {type:"boolean"}

approved_hash = confirm_training_config(
    state_mgr,
    run_state,
    training_config,
    user_confirmed=CONFIRM_TRAINING,
)
print(f"Đã xác nhận cấu hình (hash: {approved_hash[:16]}...). Bắt đầu huấn luyện...")

train_result = run_training(
    state_mgr=state_mgr,
    state=run_state,
    config=training_config,
    dataset_toml_path=dataset_toml_path,
    sd_scripts_dir=SD_SCRIPTS_DIR,
    auto_resume=AUTO_RESUME_FROM_DRIVE,
    dry_run=False,
)

metrics_pts = load_metrics_jsonl(train_result["metrics_path"])
loss_plot_path = WORKSPACE_DIR / "reports" / "loss_curve.png"
health = analyze_training_health(
    metrics_pts,
    approved_image_count=dataset_report.approved_count,
    effective_batch_size=training_config.train_batch_size * training_config.gradient_accumulation_steps,
    plot_output_path=loss_plot_path,
)

print(f"\\nChẩn đoán quá trình huấn luyện: {health.status}")
for f_msg in health.findings:
    print(f"  - {f_msg}")
for r_msg in health.recommendations:
    print(f"  -> {r_msg}")

if loss_plot_path.exists():
    display(IPyImage(filename=str(loss_plot_path)))
"""
        ),
        new_markdown_cell(
            """---
## Giai đoạn 4: Quality Control — Tạo ảnh kiểm thử, Chấm điểm & Chọn Checkpoint tốt nhất
- Sinh cùng 1 bộ 6 kịch bản kiểm thử với seed cố định (Chân dung chuẩn, Đổi trang phục, Đổi biểu cảm, Góc máy 3/4, Bối cảnh mới, Ánh sáng điện ảnh) cho các checkpoint đã lưu.
- Chấm điểm độ đồng nhất khuôn mặt (**ArcFace** so với centroid dataset gốc), độ linh hoạt bám prompt (**OpenCLIP** + đa dạng cảnh) và chất lượng ảnh tự nhiên.
- Xuất lưới so sánh trực quan (`checkpoint_comparison_grid.png`) và đề xuất checkpoint tối ưu kèm giải thích."""
        ),
        new_code_cell(
            """#@title 4.1 Tạo ảnh kiểm thử cho các checkpoint & đánh giá tự động
from IPython.display import Image as IPyImage, Markdown, display
from charlora.stage4_qc import (
    evaluate_checkpoints,
    generate_checkpoint_samples,
    render_qc_report_markdown,
)

QC_LORA_STRENGTH = 0.85 #@param {type:"number"}
QC_STEPS = 28 #@param {type:"integer"}
QC_CFG = 6.0 #@param {type:"number"}
MAX_CHECKPOINTS_TO_TEST = 5 #@param {type:"integer"}

state_mgr.mark_stage_started(run_state, "stage4_qc")

all_ckpts = sorted(Path(training_config.output_dir).glob("*.safetensors"))
if not all_ckpts:
    raise FileNotFoundError(f"Không tìm thấy checkpoint .safetensors trong {training_config.output_dir}")

# Chọn tối đa MAX_CHECKPOINTS_TO_TEST checkpoint phân bổ đều + checkpoint cuối cùng
if len(all_ckpts) > MAX_CHECKPOINTS_TO_TEST:
    indices = sorted(set(int(round(i * (len(all_ckpts) - 1) / (MAX_CHECKPOINTS_TO_TEST - 1))) for i in range(MAX_CHECKPOINTS_TO_TEST)))
    selected_ckpts = [all_ckpts[i] for i in indices]
else:
    selected_ckpts = all_ckpts

print("Các checkpoint đưa vào kiểm thử QC:")
for p in selected_ckpts:
    print(f"  - {p.name}")

qc_samples = generate_checkpoint_samples(
    checkpoint_paths=selected_ckpts,
    architecture=ARCHITECTURE,
    base_model_path=training_config.base_model_path,
    vae_path=training_config.vae_path,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    output_dir=WORKSPACE_DIR / "qc_samples",
    lora_strength=QC_LORA_STRENGTH,
    num_inference_steps=QC_STEPS,
    guidance_scale=QC_CFG,
    resolution=training_config.resolution,
)

qc_report = evaluate_checkpoints(
    checkpoint_samples=qc_samples,
    identity_centroid_path=WORKSPACE_DIR / "identity_centroid.npy",
    character_name=CHARACTER_NAME,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    workspace_dir=WORKSPACE_DIR,
    use_gpu_for_face=env_report.gpu.available,
)

run_state.best_checkpoint_path = qc_report.recommended_checkpoint_path
state_mgr.mark_stage_completed(
    run_state,
    "stage4_qc",
    summary={
        "recommended_checkpoint": qc_report.recommended_checkpoint_name,
        "recommended_lora_strength": qc_report.recommended_lora_strength,
        "justification": qc_report.justification,
    },
)

display(Markdown(render_qc_report_markdown(qc_report)))
if qc_report.contact_sheet_path and Path(qc_report.contact_sheet_path).exists():
    display(IPyImage(filename=qc_report.contact_sheet_path))
"""
        ),
        new_markdown_cell(
            """---
## Giai đoạn 5: Export — Xuất LoRA chuẩn Draw Things (Mac mini 32GB/512GB), Prompt Pack & Báo cáo cuối
- Kiểm tra sâu cấu trúc `.safetensors` (định dạng key Kohya SDXL/FLUX, Rank, dtype `fp16`/`bf16`, kiểm tra `NaN`/`Inf` và lớp zero-weight).
- Xuất trọn bộ bàn giao vào thư mục `<WORKSPACE_DIR>/export/` trên Google Drive:
  - File LoRA `.safetensors` sẵn sàng import vào Draw Things
  - `DRAW_THINGS_MAC_MINI_GUIDE.md` (hướng dẫn import & cấu hình tối ưu cho Mac mini 32GB RAM / SSD 512GB)
  - `test_prompts_pack.md` & `.json` (bộ prompt kiểm thử ảnh chân thực & keyframe video AI)
  - `export_metadata.json` & `TRAINING_REPORT.md`"""
        ),
        new_code_cell(
            """#@title 5.1 Kiểm tra tương thích Draw Things & xuất gói bàn giao hoàn chỉnh
from IPython.display import Markdown, display
from charlora.stage5_export import export_final_bundle

# Có thể ghi đè đường dẫn checkpoint thủ công nếu muốn chọn checkpoint khác kết quả đề xuất
OVERRIDE_BEST_CHECKPOINT = "" #@param {type:"string"}
best_ckpt = OVERRIDE_BEST_CHECKPOINT or qc_report.recommended_checkpoint_path

state_mgr.mark_stage_started(run_state, "stage5_export")

export_bundle = export_final_bundle(
    best_checkpoint_path=best_ckpt,
    workspace_dir=WORKSPACE_DIR,
    character_name=CHARACTER_NAME,
    trigger_word=TRIGGER_WORD,
    class_word=CLASS_WORD,
    architecture=ARCHITECTURE,
    base_model_path=training_config.base_model_path,
    recommended_lora_strength=qc_report.recommended_lora_strength,
    stage1_summary=run_state.stages["stage1_env"].summary,
    stage2_summary=run_state.stages["stage2_dataset"].summary,
    stage3_summary=run_state.stages["stage3_training"].summary,
    stage4_summary=run_state.stages["stage4_qc"].summary,
)

run_state.exported_lora_path = export_bundle["exported_lora_path"]
state_mgr.mark_stage_completed(run_state, "stage5_export", summary=export_bundle)

print("ĐÃ XUẤT GÓI BÀN GIAO THÀNH CÔNG VÀO GOOGLE DRIVE:")
for k, v in export_bundle.items():
    if k != "inspection":
        print(f"  - {k}: {v}")

display(Markdown(Path(export_bundle["draw_things_guide_path"]).read_text(encoding="utf-8")))
display(Markdown(Path(export_bundle["training_report_path"]).read_text(encoding="utf-8")))
"""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "colab": {
                "name": "Character_LoRA_Colab_Pipeline.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
    )
    nbformat.validate(nb)

    # Syntax-check every code cell via AST
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"colab_cell_{idx}")
    return nb


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / "Character_LoRA_Colab_Pipeline.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    with out_path.open("w", encoding="utf-8") as fh:
        nbformat.write(notebook, fh)
    print(f"Generated and validated {out_path} ({len(notebook.cells)} cells)")
