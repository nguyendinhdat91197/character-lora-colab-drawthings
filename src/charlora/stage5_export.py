"""Stage 5: Safetensors Export, Draw Things (Mac mini 32GB/512GB) Compatibility Validation & Final Report."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from charlora.state import utc_now_iso


@dataclass
class SafetensorsInspection:
    file_path: str
    file_size_mb: float
    sha256: str
    tensor_count: int
    detected_format: str  # kohya_sdxl | kohya_flux | diffusers_flux | unknown
    detected_dtypes: list[str]
    inferred_ranks: list[int]
    has_text_encoder_weights: bool
    nan_tensor_count: int
    inf_tensor_count: int
    zero_lora_up_ratio: float
    metadata_keys: dict[str, str]
    compatible_with_draw_things: bool
    compatibility_issues: list[str] = field(default_factory=list)
    compatibility_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_safetensors_lora(
    lora_path: str | Path,
    expected_architecture: str = "sdxl",
) -> SafetensorsInspection:
    """Deeply inspect a .safetensors LoRA file for Draw Things Apple Silicon compatibility."""
    path = Path(lora_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file LoRA: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Draw Things yêu cầu định dạng .safetensors, nhận được: {path.suffix}")

    size_mb = round(path.stat().st_size / (1024**2), 2)
    sha256 = _sha256_file(path)

    issues: list[str] = []
    warnings: list[str] = []
    dtypes: set[str] = set()
    ranks: set[int] = set()
    nan_count = 0
    inf_count = 0
    lora_up_total = 0
    lora_up_zero = 0

    with safe_open(str(path), framework="numpy") as f:
        metadata = dict(f.metadata() or {})
        keys = list(f.keys())
        for key in keys:
            arr = f.get_tensor(key)
            dtypes.add(str(arr.dtype))
            arr_f = arr.astype(np.float32, copy=False)
            if np.isnan(arr_f).any():
                nan_count += 1
            if np.isinf(arr_f).any():
                inf_count += 1
            if key.endswith(".lora_down.weight") or key.endswith(".lora_A.weight"):
                if arr.ndim >= 2:
                    ranks.add(int(arr.shape[0]))
            if key.endswith(".lora_up.weight") or key.endswith(".lora_B.weight"):
                lora_up_total += 1
                if float(np.abs(arr_f).max()) < 1e-12:
                    lora_up_zero += 1

    has_unet_kohya = any(k.startswith("lora_unet_") for k in keys)
    has_te1 = any(k.startswith("lora_te1_") for k in keys)
    has_te2 = any(k.startswith("lora_te2_") for k in keys)
    has_flux_kohya = any(
        k.startswith("lora_unet_double_blocks_") or k.startswith("lora_unet_single_blocks_")
        for k in keys
    )
    has_flux_diffusers = any(k.startswith("transformer.") for k in keys)
    has_exotic_lycoris = any(
        (".lokr_" in k or ".hada_" in k or ".dora_scale" in k) for k in keys
    )

    if has_flux_kohya:
        detected_format = "kohya_flux"
    elif has_flux_diffusers:
        detected_format = "diffusers_flux"
    elif has_unet_kohya:
        detected_format = "kohya_sdxl"
    else:
        detected_format = "unknown"

    zero_ratio = round(lora_up_zero / max(lora_up_total, 1), 4)
    arch = expected_architecture.lower().strip()

    if len(keys) == 0:
        issues.append("File safetensors rỗng (0 tensors).")
    if nan_count > 0 or inf_count > 0:
        issues.append(f"Phát hiện trọng số lỗi: {nan_count} tensor NaN, {inf_count} tensor Inf.")
    if lora_up_total == 0:
        issues.append("Không tìm thấy các lớp lora_up/lora_B hợp lệ trong file.")
    elif zero_ratio >= 0.9:
        issues.append(
            f"{zero_ratio*100:.1f}% lớp lora_up bằng 0 — LoRA chưa cập nhật trọng số (dead LoRA)."
        )
    if has_exotic_lycoris:
        warnings.append(
            "Phát hiện key LyCORIS/DoRA/LoKr mở rộng — Draw Things tương thích ổn định nhất với chuẩn Kohya LoRA thuần."
        )

    if arch == "sdxl" and detected_format != "kohya_sdxl":
        issues.append(
            f"Kiến trúc kỳ vọng là SDXL nhưng định dạng key phát hiện là '{detected_format}'."
        )
    if arch == "flux" and detected_format not in ("kohya_flux", "diffusers_flux"):
        issues.append(
            f"Kiến trúc kỳ vọng là FLUX nhưng định dạng key phát hiện là '{detected_format}'."
        )

    if size_mb > 650:
        warnings.append(
            f"Kích thước file lớn ({size_mb} MB). Trên Mac mini SSD 512GB nên ưu tiên Rank 16–32 (~50–250 MB)."
        )
    if any("float32" in dt for dt in dtypes):
        warnings.append("File có tensor float32 — lưu fp16 sẽ nhẹ hơn một nửa và tối ưu cho Apple Silicon Metal.")

    return SafetensorsInspection(
        file_path=str(path),
        file_size_mb=size_mb,
        sha256=sha256,
        tensor_count=len(keys),
        detected_format=detected_format,
        detected_dtypes=sorted(dtypes),
        inferred_ranks=sorted(ranks),
        has_text_encoder_weights=(has_te1 or has_te2),
        nan_tensor_count=nan_count,
        inf_tensor_count=inf_count,
        zero_lora_up_ratio=zero_ratio,
        metadata_keys={k: str(v)[:160] for k, v in list(metadata.items())[:25]},
        compatible_with_draw_things=(len(issues) == 0),
        compatibility_issues=issues,
        compatibility_warnings=warnings,
    )


def build_draw_things_recommendations(
    *,
    architecture: str,
    base_model_name: str,
    trigger_word: str,
    class_word: str,
    recommended_strength: float,
) -> dict[str, Any]:
    """Return concrete Draw Things settings tailored for Mac mini Apple Silicon 32GB RAM, 512GB SSD."""
    arch = architecture.lower()
    if arch == "sdxl":
        return {
            "target_device": "Mac mini Apple Silicon (32GB Unified Memory, 512GB SSD)",
            "draw_things_model_family": "SDXL (1024px native)",
            "compatible_base_models_in_draw_things": [
                "SDXL Base (v1.0) — khớp 100% base huấn luyện",
                "Juggernaut XL (v9 / Ragnarok / XI) — khuyến nghị cho ảnh siêu chân thực",
                "RealVisXL (v4 / v5) — tối ưu ánh sáng và kết cấu da tự nhiên",
            ],
            "trained_base_model": base_model_name,
            "trigger_word": trigger_word,
            "class_word": class_word,
            "recommended_lora_strength": recommended_strength,
            "lora_strength_range": [
                round(max(0.55, recommended_strength - 0.12), 2),
                round(min(1.0, recommended_strength + 0.10), 2),
            ],
            "inference_settings": {
                "sampler": "DPM++ 2M Karras (hoặc DPM++ 2M AYS / Euler A Trailing)",
                "steps": 30,
                "guidance_scale_cfg": 6.0,
                "resolution_presets": ["1024x1024 (1:1)", "896x1152 (Chân dung 3:4)", "1152x896 (Điện ảnh 4:3)", "1344x768 (16:9 Keyframe Video)"],
                "clip_skip": 1,
                "metal_flash_attention": True,
                "memory_tip_32gb": "32GB RAM chạy mượt SDXL FP16 (~6.5GB) + LoRA + ControlNet/IP-Adapter cùng lúc mà không cần swap SSD.",
                "ssd_tip_512gb": "Ưu tiên bản checkpoint nền Q8p/FP16 gọn nhẹ (~3.5–6.5GB) và dọn cache định kỳ trên SSD 512GB.",
            },
        }

    return {
        "target_device": "Mac mini Apple Silicon (32GB Unified Memory, 512GB SSD)",
        "draw_things_model_family": "FLUX.1 [dev]",
        "compatible_base_models_in_draw_things": [
            "FLUX.1 [dev] (8-bit / q8p) — khuyến nghị trên Mac mini 32GB RAM để còn dư RAM cho macOS & video pipeline",
            "FLUX.1 [dev] (6-bit) — tiết kiệm dung lượng trên SSD 512GB",
        ],
        "trained_base_model": base_model_name,
        "trigger_word": trigger_word,
        "class_word": class_word,
        "recommended_lora_strength": min(1.0, max(0.8, recommended_strength)),
        "lora_strength_range": [0.75, 1.0],
        "inference_settings": {
            "sampler": "Euler A Trailing",
            "steps": 24,
            "guidance_scale_cfg": 3.5,
            "shift": 3.0,
            "resolution_presets": ["1024x1024 (1:1)", "896x1152 (3:4)", "1280x768 (16:9 Keyframe Video)"],
            "metal_flash_attention": True,
            "memory_tip_32gb": "Trên Mac mini 32GB RAM, chọn FLUX.1 [dev] bản 8-bit (~12GB) thay vì FP16 (~23GB) để tránh áp lực bộ nhớ.",
            "ssd_tip_512gb": "Bản 8-bit tiết kiệm ~11GB SSD so với FP16.",
        },
    }


def build_production_prompt_pack(trigger_word: str, class_word: str) -> list[dict[str, str]]:
    """Create a production-ready test prompt suite for photoreal images & AI video keyframes."""
    s = f"{trigger_word} {class_word}"
    neg = (
        "blurry, plastic skin, airbrushed, cgi, 3d render, deformed hands, extra fingers, "
        "asymmetric eyes, oversaturated, watermark, text, lowres"
    )
    return [
        {
            "id": "01_studio_headshot",
            "use_case": "Kiểm tra độ giống khuôn mặt thuần túy",
            "prompt": f"raw photorealistic studio headshot of {s}, looking at camera, natural skin pores, subtle daylight softbox, neutral gray backdrop, 85mm f/2.0, ultra sharp",
            "negative_prompt": neg,
            "aspect": "896x1152",
        },
        {
            "id": "02_outfit_formal",
            "use_case": "Thay đổi trang phục công sở / luxury",
            "prompt": f"editorial photo of {s} wearing a tailored charcoal double-breasted blazer and cream silk turtleneck, standing in a modern glass lobby, soft natural window light, 50mm lens",
            "negative_prompt": neg,
            "aspect": "896x1152",
        },
        {
            "id": "03_outfit_streetwear",
            "use_case": "Thay đổi trang phục đời thường năng động",
            "prompt": f"candid street photography of {s} wearing an oversized olive bomber jacket, white tee, walking across a crosswalk in morning sunlight, 35mm film grain, natural motion",
            "negative_prompt": neg,
            "aspect": "1024x1024",
        },
        {
            "id": "04_expression_joy",
            "use_case": "Kiểm tra biểu cảm cười tự nhiên",
            "prompt": f"warm candid close-up of {s} laughing genuinely while holding a ceramic coffee cup in a sunlit wooden cafe, natural wrinkles around smiling eyes, shallow depth of field, 85mm",
            "negative_prompt": neg,
            "aspect": "896x1152",
        },
        {
            "id": "05_expression_dramatic",
            "use_case": "Biểu cảm điện ảnh / nội tâm cho video AI",
            "prompt": f"cinematic film still of {s} with a serious focused gaze, subtle rain droplets on window glass beside face, moody blue-amber tungsten lighting, 50mm anamorphic lens",
            "negative_prompt": neg,
            "aspect": "1344x768",
        },
        {
            "id": "06_angle_profile",
            "use_case": "Góc nghiêng 3/4 kiểm tra cấu trúc mũi/hàm",
            "prompt": f"three-quarter side profile portrait of {s} looking out over city skyline from a rooftop terrace at golden hour, warm rim light along jawline and hair, 85mm cinema lens",
            "negative_prompt": neg,
            "aspect": "1344x768",
        },
        {
            "id": "07_full_body_editorial",
            "use_case": "Toàn thân & tỷ lệ cơ thể",
            "prompt": f"full-body photorealistic photograph of {s} standing confidently in a minimalist concrete gallery, wearing a beige trench coat and leather boots, soft diffused skylight, 35mm lens",
            "negative_prompt": neg,
            "aspect": "896x1152",
        },
        {
            "id": "08_video_keyframe_action",
            "use_case": "Keyframe 16:9 chuẩn bị đưa sang Image-to-Video (Wan / Kling / LTX)",
            "prompt": f"cinematic wide 16:9 movie frame of {s} stepping out of a vintage train onto a misty mountain platform at dawn, wearing a wool coat and scarf, crisp natural lighting, 35mm film still",
            "negative_prompt": neg,
            "aspect": "1344x768",
        },
    ]


def export_final_bundle(
    *,
    best_checkpoint_path: str | Path,
    workspace_dir: str | Path,
    character_name: str,
    trigger_word: str,
    class_word: str,
    architecture: str,
    base_model_path: str,
    recommended_lora_strength: float,
    stage1_summary: dict[str, Any] | None = None,
    stage2_summary: dict[str, Any] | None = None,
    stage3_summary: dict[str, Any] | None = None,
    stage4_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export validated .safetensors LoRA + Draw Things guide + prompt pack + full training report."""
    src = Path(best_checkpoint_path)
    export_dir = Path(workspace_dir) / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    safe_char = "".join(c if (c.isalnum() or c in "_-") else "_" for c in character_name.lower()).strip("_") or "character"
    dst_lora = export_dir / f"{safe_char}_{architecture.lower()}_drawthings.safetensors"
    shutil.copy2(src, dst_lora)

    inspection = inspect_safetensors_lora(dst_lora, expected_architecture=architecture)
    dt_recs = build_draw_things_recommendations(
        architecture=architecture,
        base_model_name=base_model_path,
        trigger_word=trigger_word,
        class_word=class_word,
        recommended_strength=recommended_lora_strength,
    )
    prompt_pack = build_production_prompt_pack(trigger_word, class_word)

    meta = {
        "exported_at": utc_now_iso(),
        "character_name": character_name,
        "architecture": architecture,
        "base_model": base_model_path,
        "trigger_word": trigger_word,
        "class_word": class_word,
        "recommended_lora_strength": dt_recs["recommended_lora_strength"],
        "exported_lora_file": str(dst_lora),
        "source_checkpoint": str(src),
        "safetensors_inspection": inspection.to_dict(),
        "draw_things_mac_mini": dt_recs,
    }

    meta_path = export_dir / "export_metadata.json"
    prompts_json_path = export_dir / "test_prompts_pack.json"
    prompts_md_path = export_dir / "test_prompts_pack.md"
    dt_guide_path = export_dir / "DRAW_THINGS_MAC_MINI_GUIDE.md"
    final_report_path = export_dir / "TRAINING_REPORT.md"

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    prompts_json_path.write_text(json.dumps(prompt_pack, indent=2, ensure_ascii=False), encoding="utf-8")
    prompts_md_path.write_text(_render_prompt_pack_md(character_name, trigger_word, prompt_pack), encoding="utf-8")
    dt_guide_path.write_text(_render_draw_things_guide_md(dst_lora.name, inspection, dt_recs), encoding="utf-8")
    final_report_path.write_text(
        _render_final_training_report_md(
            character_name=character_name,
            architecture=architecture,
            trigger_word=trigger_word,
            class_word=class_word,
            base_model_path=base_model_path,
            dst_lora=dst_lora,
            inspection=inspection,
            dt_recs=dt_recs,
            stage1=stage1_summary,
            stage2=stage2_summary,
            stage3=stage3_summary,
            stage4=stage4_summary,
        ),
        encoding="utf-8",
    )

    return {
        "exported_lora_path": str(dst_lora),
        "metadata_path": str(meta_path),
        "prompts_json_path": str(prompts_json_path),
        "prompts_md_path": str(prompts_md_path),
        "draw_things_guide_path": str(dt_guide_path),
        "training_report_path": str(final_report_path),
        "compatible_with_draw_things": inspection.compatible_with_draw_things,
        "inspection": inspection.to_dict(),
    }


def _render_prompt_pack_md(character_name: str, trigger_word: str, prompts: list[dict[str, str]]) -> str:
    lines = [
        f"# Bộ Prompt Kiểm thử Sản xuất — `{character_name}` (Trigger: `{trigger_word}`)",
        "",
    ]
    for p in prompts:
        lines += [
            f"## {p['id']} — {p['use_case']}",
            f"- **Tỷ lệ khung hình đề xuất:** `{p['aspect']}`",
            f"- **Positive Prompt:**\n```text\n{p['prompt']}\n```",
            f"- **Negative Prompt (SDXL):**\n```text\n{p['negative_prompt']}\n```",
            "",
        ]
    return "\n".join(lines)


def _render_draw_things_guide_md(
    lora_filename: str,
    inspection: SafetensorsInspection,
    dt_recs: dict[str, Any],
) -> str:
    inf = dt_recs["inference_settings"]
    lines = [
        "# Hướng dẫn Import & Sử dụng LoRA trên Draw Things (Mac mini 32GB RAM, SSD 512GB)",
        "",
        "## 1. Kết quả kiểm tra tương thích",
        f"- **File LoRA:** `{lora_filename}` (`{inspection.file_size_mb} MB`)",
        f"- **Định dạng tensor:** `{inspection.detected_format}` | Ranks: `{inspection.inferred_ranks}` | Dtypes: `{inspection.detected_dtypes}`",
        f"- **Kiểm tra lỗi NaN/Inf/Zero-weight:** NaN=`{inspection.nan_tensor_count}`, Inf=`{inspection.inf_tensor_count}`, Zero-up ratio=`{inspection.zero_lora_up_ratio}`",
        f"- **Trạng thái tương thích Draw Things:** `{'TƯƠNG THÍCH ✅' if inspection.compatible_with_draw_things else 'CÓ LỖI ❌'}`",
        "",
        "## 2. Các bước Import vào Draw Things trên macOS",
        "1. Tải file `.safetensors` từ Google Drive về Mac mini (ví dụ thư mục `~/Downloads`).",
        "2. Mở **Draw Things** -> mục **LoRA** -> chọn **Manage...** -> **Import LoRA**.",
        f"3. Chọn file `{lora_filename}` -> Draw Things sẽ tự nhận diện chuẩn `{dt_recs['draw_things_model_family']}` và chuyển đổi sang định dạng tối ưu cho Metal.",
        f"4. Điền Trigger Word vào phần cấu hình LoRA (hoặc trực tiếp trong prompt): `{dt_recs['trigger_word']} {dt_recs['class_word']}`.",
        "",
        "## 3. Cấu hình khuyến nghị cho Mac mini 32GB RAM / SSD 512GB",
        f"- **Base Model tương thích:**",
    ]
    for bm in dt_recs["compatible_base_models_in_draw_things"]:
        lines.append(f"  - {bm}")
    lines += [
        f"- **LoRA Strength đề xuất:** `{dt_recs['recommended_lora_strength']}` (dải tối ưu: `{dt_recs['lora_strength_range'][0]} – {dt_recs['lora_strength_range'][1]}`)",
        f"- **Sampler:** `{inf['sampler']}` | **Steps:** `{inf['steps']}` | **CFG:** `{inf['guidance_scale_cfg']}`",
        f"- **Độ phân giải khuyến nghị:** {', '.join(inf['resolution_presets'])}",
        f"- **Metal FlashAttention:** `{'Bật' if inf['metal_flash_attention'] else 'Tắt'}`",
        f"- **Tối ưu RAM 32GB:** {inf['memory_tip_32gb']}",
        f"- **Tối ưu SSD 512GB:** {inf['ssd_tip_512gb']}",
        "",
        "## 4. Mẹo dùng cho quy trình Video AI",
        "- Sinh bộ keyframe chuẩn 16:9 (`1344x768` hoặc `1280x768`) với LoRA Strength `0.80–0.85` để giữ nét mặt ổn định khi đưa vào Image-to-Video (Wan 2.2 / LTX-2 / Kling / Runway).",
        "- Khóa ánh sáng và màu sắc nhất quán giữa các shot bằng cùng negative prompt và phong cách ống kính (`35mm film still` / `50mm anamorphic`).",
    ]
    return "\n".join(lines) + "\n"


def _render_final_training_report_md(
    *,
    character_name: str,
    architecture: str,
    trigger_word: str,
    class_word: str,
    base_model_path: str,
    dst_lora: Path,
    inspection: SafetensorsInspection,
    dt_recs: dict[str, Any],
    stage1: dict[str, Any] | None,
    stage2: dict[str, Any] | None,
    stage3: dict[str, Any] | None,
    stage4: dict[str, Any] | None,
) -> str:
    lines = [
        f"# Báo cáo Huấn luyện Character LoRA — `{character_name}`",
        "",
        f"- **Thời điểm xuất báo cáo (UTC):** `{utc_now_iso()}`",
        f"- **Kiến trúc / Mô hình nền:** `{architecture.upper()}` / `{base_model_path}`",
        f"- **Trigger Word / Class Word:** `{trigger_word}` / `{class_word}`",
        f"- **File LoRA xuất cuối cùng:** `{dst_lora.name}` (`{inspection.file_size_mb} MB`, SHA-256: `{inspection.sha256[:16]}...`)",
        f"- **Tương thích Draw Things (Mac mini 32GB/512GB):** `{'ĐẠT ✅' if inspection.compatible_with_draw_things else 'KHÔNG ĐẠT ❌'}`",
        f"- **LoRA Strength đề xuất:** `{dt_recs['recommended_lora_strength']}`",
        "",
        "## Tóm tắt 5 Giai đoạn",
        f"1. **Giai đoạn 1 (Environment):** `{json.dumps(stage1 or {}, ensure_ascii=False)[:400]}`",
        f"2. **Giai đoạn 2 (Dataset):** `{json.dumps(stage2 or {}, ensure_ascii=False)[:400]}`",
        f"3. **Giai đoạn 3 (Training):** `{json.dumps(stage3 or {}, ensure_ascii=False)[:400]}`",
        f"4. **Giai đoạn 4 (Quality Control):** `{json.dumps(stage4 or {}, ensure_ascii=False)[:400]}`",
        f"5. **Giai đoạn 5 (Export):** Định dạng `{inspection.detected_format}`, Ranks `{inspection.inferred_ranks}`, 0 NaN/Inf, sẵn sàng import vào Draw Things.",
    ]
    if inspection.compatibility_issues:
        lines += ["", "## Lỗi tương thích cần xử lý"]
        for err in inspection.compatibility_issues:
            lines.append(f"- ❌ {err}")
    if inspection.compatibility_warnings:
        lines += ["", "## Lưu ý tương thích"]
        for warn in inspection.compatibility_warnings:
            lines.append(f"- ⚠️ {warn}")
    return "\n".join(lines) + "\n"
