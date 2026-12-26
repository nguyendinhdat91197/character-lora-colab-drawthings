"""Generate and validate the Kaggle 2xT4 Hybrid SDXL + LoRA -> FLUX.1-schnell Batch Notebook."""

from __future__ import annotations

import ast
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_OWNER = "nguyendinhdat91197"
REPO_NAME = "character-lora-colab-drawthings"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"


def build_kaggle_notebook() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            """# Character LoRA Batch Studio (Kaggle 2×T4) — RealVisXL V5.0 + FLUX.1-schnell Refine

Pipeline lai 2 bước tối ưu riêng cho **Kaggle GPU T4 ×2 (2 × 15GB VRAM)**:
1. **Pass 1 — Identity Generation (2×T4 song song):** Sinh ảnh gốc bằng **SDXL (`SG161222/RealVisXL_V5.0` FP16 + `sdxl-vae-fp16-fix`) + Character LoRA `.safetensors`** (`ohwx`, strength `0.9`) để khóa chuẩn 100% khuôn mặt nhân vật.
2. **Pass 2 — FLUX.1-schnell NF4 Img2Img Refine (2×T4 song song):**
   - Pre-encode toàn bộ prompt 1 lần duy nhất bằng T5-XXL + CLIP-L rồi giải phóng text encoders (tiết kiệm >10GB VRAM & RAM).
   - Nạp **FLUX.1-schnell NF4** song song trên 2 GPU T4 (`strength=0.28`, `steps=12` -> 3 bước khử nhiễu sắc nét) để nâng cấp ánh sáng, kết cấu da và độ điện ảnh chuẩn FLUX mà không lệch mặt.
3. **Đầu ra đầy đủ trong `/kaggle/working/batch_outputs/`:**
   - `pass1_sdxl/` (ảnh gốc SDXL + LoRA)
   - `pass2_flux/` (ảnh đã tinh chỉnh FLUX.1-schnell)
   - `compare_pairs/` + `contact_sheet_compare.jpg` (so sánh trực quan cạnh nhau)
   - `batch_outputs.zip` + `manifest.json` + `run_summary.json`
"""
        ),
        new_code_cell(
            f"""# Bước 1: Kiểm tra GPU 2xT4 & cài đặt dependencies (giữ nguyên PyTorch CUDA gốc của Kaggle)
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run(["nvidia-smi"], check=False)
free_tmp = shutil.disk_usage("/tmp").free / (1024**3)
free_work = shutil.disk_usage("/kaggle/working").free / (1024**3) if Path("/kaggle/working").exists() else 0.0
print(f"Disk free: /tmp={{free_tmp:.1f}} GB | /kaggle/working={{free_work:.1f}} GB", flush=True)

# Cài các thư viện cần thiết (không ghi đè torch/torchvision của Kaggle)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--upgrade",
        "diffusers>=0.32.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "peft>=0.13.0",
        "bitsandbytes>=0.44.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
    ],
    check=True,
)

# Clone hoặc cập nhật repo pipeline
REPO_URL = "{REPO_URL}"
REPO_DIR = Path("/tmp/character-lora-colab-drawthings")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

src_dir = str(REPO_DIR / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

import torch
print(f"PyTorch {{torch.__version__}} | CUDA GPUs: {{torch.cuda.device_count()}}", flush=True)
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {{i}}: {{props.name}} ({{props.total_memory / 1024**3:.1f}} GB)", flush=True)
"""
        ),
        new_code_cell(
            """# Bước 2: Cấu hình tham số batch & tự động tìm file LoRA + Prompt Pack trong /kaggle/input
import json
from pathlib import Path

# === CẤU HÌNH NGƯỜI DÙNG ===
TRIGGER_WORD = "ohwx"
LORA_SCALE = 0.90
SDXL_STEPS = 30
SDXL_GUIDANCE_SCALE = 6.0
SEEDS_PER_PROMPT = 2          # 8 prompt x 2 seed = 16 ảnh gốc + 16 ảnh FLUX refine
BASE_SEED = 1000

ENABLE_FLUX_REFINE = True
FLUX_STRENGTH = 0.28          # Nhẹ (0.24 - 0.30) để nâng chất ảnh FLUX mà vẫn giữ nguyên mặt
FLUX_STEPS = 12               # int(12 * 0.28) = 3 bước FLUX.1-schnell sắc nét
FLUX_GUIDANCE_SCALE = 0.0     # Bắt buộc 0.0 cho FLUX.1-schnell

OUTPUT_DIR = "/kaggle/working/batch_outputs"

# Tự động tìm file .safetensors và prompts JSON/CSV trong /kaggle/input
input_root = Path("/kaggle/input")
lora_files = sorted(input_root.rglob("*.safetensors")) if input_root.exists() else []
if not lora_files:
    raise FileNotFoundError(
        "Không tìm thấy file .safetensors trong /kaggle/input! Hãy attach Kaggle Dataset chứa file LoRA."
    )
LORA_PATH = str(lora_files[0])

prompt_files = []
if input_root.exists():
    for pat in ("*prompts*.json", "*prompts*.csv", "*prompts*.txt"):
        prompt_files.extend(sorted(input_root.rglob(pat)))

if prompt_files:
    PROMPTS_PATH = str(prompt_files[0])
else:
    # Fallback bộ 8 prompt mẫu chuẩn nếu dataset chỉ chứa file LoRA
    fallback_prompts = [
        {
            "id": "01_studio_headshot",
            "prompt": f"raw photorealistic studio headshot of {TRIGGER_WORD} young Asian woman, looking at camera, natural skin pores, subtle daylight softbox, neutral gray backdrop, 85mm f/2.0, ultra sharp",
            "aspect": "896x1152",
        },
        {
            "id": "02_outfit_formal",
            "prompt": f"editorial photo of {TRIGGER_WORD} young Asian woman wearing a tailored charcoal double-breasted blazer and cream silk turtleneck, standing in a modern glass lobby, soft natural window light, 50mm lens",
            "aspect": "896x1152",
        },
        {
            "id": "03_outfit_streetwear",
            "prompt": f"candid street photography of {TRIGGER_WORD} young Asian woman wearing an oversized olive bomber jacket, white tee, walking across a crosswalk in morning sunlight, 35mm film grain, natural motion",
            "aspect": "1024x1024",
        },
        {
            "id": "04_expression_joy",
            "prompt": f"warm candid close-up of {TRIGGER_WORD} young Asian woman laughing genuinely while holding a ceramic coffee cup in a sunlit wooden cafe, natural wrinkles around smiling eyes, shallow depth of field, 85mm",
            "aspect": "896x1152",
        },
    ]
    PROMPTS_PATH = "/tmp/default_prompts.json"
    Path(PROMPTS_PATH).write_text(json.dumps(fallback_prompts, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"LoRA file:   {LORA_PATH}")
print(f"Prompt pack: {PROMPTS_PATH}")
print(f"Output dir:  {OUTPUT_DIR}")
"""
        ),
        new_code_cell(
            """# Bước 3: Chạy Pipeline Lai 2 Bước (Pass 1 RealVisXL + LoRA -> Pass 2 FLUX.1-schnell NF4 Refine) trên 2xT4
from charlora.kaggle_batch import HybridBatchConfig, run_hybrid_batch

cfg = HybridBatchConfig(
    lora_path=LORA_PATH,
    prompts_path=PROMPTS_PATH,
    output_dir=OUTPUT_DIR,
    trigger_word=TRIGGER_WORD,
    lora_scale=LORA_SCALE,
    sdxl_steps=SDXL_STEPS,
    sdxl_guidance_scale=SDXL_GUIDANCE_SCALE,
    seeds_per_prompt=SEEDS_PER_PROMPT,
    base_seed=BASE_SEED,
    enable_flux_refine=ENABLE_FLUX_REFINE,
    flux_strength=FLUX_STRENGTH,
    flux_steps=FLUX_STEPS,
    flux_guidance_scale=FLUX_GUIDANCE_SCALE,
    hf_cache_dir="/tmp/hf_cache",
    max_gpus=2,
)

summary = run_hybrid_batch(cfg)
print(json.dumps(summary, indent=2, ensure_ascii=False))
"""
        ),
        new_code_cell(
            """# Bước 4: Hiển thị Contact Sheet so sánh Pass 1 (SDXL + LoRA) vs Pass 2 (FLUX.1-schnell Refine)
from IPython.display import Image as IPyImage, display
from pathlib import Path

sheet_path = Path(OUTPUT_DIR) / "contact_sheet_compare.jpg"
if sheet_path.exists():
    display(IPyImage(filename=str(sheet_path)))
else:
    print("Không tìm thấy contact_sheet_compare.jpg")

zip_path = Path(OUTPUT_DIR) / "batch_outputs.zip"
if zip_path.exists():
    print(f"Sẵn sàng tải về: {zip_path} ({zip_path.stat().st_size / 1024**2:.1f} MB)")
"""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
    )

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"kaggle_cell_{idx}")
    return nb


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / "Kaggle_2xT4_SDXL_FLUX_Batch.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_kaggle_notebook()
    with out_path.open("w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
    print(f"Generated and AST-validated Kaggle notebook -> {out_path}")


if __name__ == "__main__":
    main()
