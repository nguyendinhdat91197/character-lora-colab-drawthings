"""Stage 4: Multi-checkpoint Quality Control, Face Consistency, Prompt Flexibility & Best Checkpoint Selection."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from charlora.stage2_dataset import FaceAnalyzer, build_default_face_analyzer


@dataclass
class QcPromptSpec:
    category: str
    label: str
    prompt: str
    negative_prompt: str
    seed: int


def build_qc_prompt_suite(trigger_word: str, class_word: str = "woman") -> list[QcPromptSpec]:
    """Standardized 6-axis photorealistic + video-keyframe QC benchmark suite."""
    subj = f"{trigger_word} {class_word}"
    neg = (
        "blurry, deformed, distorted face, extra fingers, plastic skin, airbrushed, "
        "cgi, 3d render, cartoon, oversaturated, watermark, lowres, worst quality"
    )
    return [
        QcPromptSpec(
            category="identity_neutral",
            label="Chân dung chuẩn",
            prompt=(
                f"raw photorealistic close-up portrait of {subj}, looking directly at camera, "
                "natural skin texture, subtle pores, neutral soft studio lighting, 85mm lens, f/2.0, sharp focus"
            ),
            negative_prompt=neg,
            seed=1001,
        ),
        QcPromptSpec(
            category="outfit_change",
            label="Đổi trang phục",
            prompt=(
                f"editorial fashion photo of {subj} wearing a tailored burgundy velvet blazer over a white silk blouse, "
                "medium shot, clean minimalist architectural background, natural daylight, 50mm lens"
            ),
            negative_prompt=neg,
            seed=1002,
        ),
        QcPromptSpec(
            category="expression_change",
            label="Đổi biểu cảm",
            prompt=(
                f"candid photorealistic medium close-up of {subj} laughing warmly with genuine joy, "
                "eyes crinkling naturally, casual cream knit sweater, soft sunlit cafe interior, 85mm lens"
            ),
            negative_prompt=neg,
            seed=1003,
        ),
        QcPromptSpec(
            category="camera_angle",
            label="Đổi góc máy 3/4",
            prompt=(
                f"cinematic three-quarter side profile medium shot of {subj} turning toward the camera from a slightly low angle, "
                "wearing a dark trench coat, crisp wind-swept hair, urban street depth of field, 35mm film still"
            ),
            negative_prompt=neg,
            seed=1004,
        ),
        QcPromptSpec(
            category="scene_background",
            label="Đổi bối cảnh",
            prompt=(
                f"cinematic film still of {subj} standing on a rainy neon-lit Tokyo street at night, "
                "holding a clear umbrella, black leather jacket, reflections on wet asphalt, shallow depth of field, 50mm anamorphic"
            ),
            negative_prompt=neg,
            seed=1005,
        ),
        QcPromptSpec(
            category="cinematic_lighting",
            label="Ánh sáng điện ảnh",
            prompt=(
                f"photorealistic golden hour portrait of {subj} by a coastal cliff at sunset, "
                "warm rim light highlighting hair and cheek contour, linen shirt, serene confident gaze, cinema camera still"
            ),
            negative_prompt=neg,
            seed=1006,
        ),
    ]


class TextImageScorer(Protocol):
    backend_name: str

    def score(self, image: Image.Image, text: str) -> float:
        ...


class OpenClipScorer:
    """Local OpenCLIP ViT-B-32 scorer for measuring prompt adherence / flexibility."""

    def __init__(self, device: str | None = None) -> None:
        import open_clip  # type: ignore
        import torch  # type: ignore

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval()
        self.backend_name = "open_clip_ViT-B-32"

    def score(self, image: Image.Image, text: str) -> float:
        import torch  # type: ignore

        with torch.no_grad():
            img_t = self.preprocess(image).unsqueeze(0).to(self.device)
            txt_t = self.tokenizer([text]).to(self.device)
            img_f = self.model.encode_image(img_t)
            txt_f = self.model.encode_text(txt_t)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
            raw_cos = float((img_f @ txt_f.T).item())
        # Map typical CLIP cosine range [0.15, 0.38] -> [0.0, 1.0]
        return float(np.clip((raw_cos - 0.15) / 0.23, 0.0, 1.0))


class HeuristicFlexibilityScorer:
    """Offline fallback scorer using image visual clarity & color richness when OpenCLIP isn't installed."""

    backend_name = "heuristic_fallback"

    def score(self, image: Image.Image, text: str) -> float:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        std_val = float(arr.std())
        return float(np.clip(std_val / 75.0, 0.2, 0.85))


def build_default_clip_scorer() -> TextImageScorer:
    try:
        return OpenClipScorer()
    except Exception:
        return HeuristicFlexibilityScorer()


def _extract_step_from_checkpoint_name(path: Path) -> int:
    match = re.search(r"[-_](?:step)?(\d+)\.safetensors$", path.name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 999999


def generate_checkpoint_samples(
    *,
    checkpoint_paths: list[str | Path],
    architecture: str,
    base_model_path: str,
    trigger_word: str,
    class_word: str,
    output_dir: str | Path,
    vae_path: str | None = None,
    lora_strength: float = 0.85,
    num_inference_steps: int = 28,
    guidance_scale: float = 6.0,
    resolution: int = 1024,
) -> dict[str, dict[str, str]]:
    """Generate apples-to-apples test images across checkpoints on Colab GPU via Diffusers."""
    import torch  # type: ignore
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, FluxPipeline, StableDiffusionXLPipeline  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_hw = device == "cuda" and torch.cuda.get_device_properties(0).major >= 8
    dtype = torch.bfloat16 if bf16_hw else (torch.float16 if device == "cuda" else torch.float32)

    prompts = build_qc_prompt_suite(trigger_word, class_word)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    arch = architecture.lower()
    if arch == "sdxl":
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "use_safetensors": True,
            "low_cpu_mem_usage": True,
        }
        if vae_path:
            kwargs["vae"] = AutoencoderKL.from_pretrained(vae_path, torch_dtype=dtype)
        # Prefer diffusers repo with low_cpu_mem_usage=True to avoid from_single_file 12GB CPU RAM spikes on Colab Free
        if "realvisxl" in base_model_path.lower():
            pipe = StableDiffusionXLPipeline.from_pretrained(
                "SG161222/RealVisXL_V5.0",
                variant="fp16" if dtype == torch.float16 else None,
                **kwargs,
            )
        elif Path(base_model_path).is_file() and "sd_xl_base_1.0" not in base_model_path.lower():
            pipe = StableDiffusionXLPipeline.from_single_file(base_model_path, **kwargs)
        else:
            repo_id = (
                "stabilityai/stable-diffusion-xl-base-1.0"
                if Path(base_model_path).is_file()
                else base_model_path
            )
            pipe = StableDiffusionXLPipeline.from_pretrained(
                repo_id,
                variant="fp16" if dtype == torch.float16 else None,
                **kwargs,
            )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
        if device == "cuda":
            pipe.to("cuda")
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            elif hasattr(getattr(pipe, "vae", None), "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
        else:
            pipe.enable_model_cpu_offload()
    elif arch == "flux":
        pipe = FluxPipeline.from_pretrained(base_model_path, torch_dtype=dtype)
        pipe.enable_model_cpu_offload()
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    generated: dict[str, dict[str, str]] = {}
    for ckpt in checkpoint_paths:
        ckpt_path = Path(ckpt)
        ckpt_key = ckpt_path.stem
        ckpt_out = out_root / ckpt_key
        ckpt_out.mkdir(parents=True, exist_ok=True)

        # Resume cleanly if all 6 images for this checkpoint already exist
        existing_all = {spec.category: str(ckpt_out / f"{spec.category}.png") for spec in prompts}
        if all(Path(p).exists() and Path(p).stat().st_size > 10_000 for p in existing_all.values()):
            generated[str(ckpt_path)] = existing_all
            continue

        pipe.unload_lora_weights()
        pipe.load_lora_weights(str(ckpt_path.parent), weight_name=ckpt_path.name)

        cat_map: dict[str, str] = {}
        for spec in prompts:
            img_path = ckpt_out / f"{spec.category}.png"
            if img_path.exists() and img_path.stat().st_size > 10_000:
                cat_map[spec.category] = str(img_path)
                continue
            gen = torch.Generator(device="cpu").manual_seed(spec.seed)
            if arch == "sdxl":
                result = pipe(
                    prompt=spec.prompt,
                    negative_prompt=spec.negative_prompt,
                    width=resolution,
                    height=resolution,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    cross_attention_kwargs={"scale": lora_strength},
                    generator=gen,
                )
            else:
                result = pipe(
                    prompt=spec.prompt,
                    width=resolution,
                    height=resolution,
                    num_inference_steps=max(20, num_inference_steps),
                    guidance_scale=3.5,
                    joint_attention_kwargs={"scale": lora_strength},
                    generator=gen,
                )
            result.images[0].save(img_path)
            cat_map[spec.category] = str(img_path)

        generated[str(ckpt_path)] = cat_map

    import gc
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return generated


def _visual_quality_score(image_rgb: Image.Image) -> tuple[float, list[str]]:
    """Score natural sharpness & exposure (penalizing both blurry underfit and fried overfit)."""
    arr = np.asarray(image_rgb, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    scale = 512.0 / max(min(h, w), 1)
    gray_norm = (
        cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    blur_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[:, :, 1].mean()) / 255.0
    clipped = float(((gray <= 4) | (gray >= 251)).mean())

    notes: list[str] = []
    # Ideal natural photographic Laplacian variance on 512px short-side: ~80..4200
    if blur_var < 45:
        sharp_score = blur_var / 45.0 * 0.5
        notes.append("ảnh hơi mờ (dấu hiệu underfit)")
    elif blur_var > 4500:
        sharp_score = max(0.35, 1.0 - (blur_var - 4500) / 4000.0)
        notes.append("nhiễu/sắc nét quá gắt (dấu hiệu overfit/cháy nét)")
    else:
        sharp_score = 1.0

    sat_penalty = max(0.0, (mean_sat - 0.68) * 1.5)
    if sat_penalty > 0.12:
        notes.append("độ bão hòa màu quá gắt")
    clip_penalty = max(0.0, (clipped - 0.22) * 1.2)
    score = float(np.clip(sharp_score - sat_penalty - clip_penalty, 0.0, 1.0))
    return round(score, 4), notes


@dataclass
class CheckpointQcMetrics:
    checkpoint_path: str
    checkpoint_name: str
    step: int
    identity_score: float
    flexibility_score: float
    cross_scene_diversity: float
    visual_quality_score: float
    composite_score: float
    diagnosis: str  # UNDERFIT | SWEET_SPOT | OVERFIT_RIGID | ARTIFACT_FRIED
    category_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class QcComparisonReport:
    character_name: str
    trigger_word: str
    recommended_checkpoint_path: str
    recommended_checkpoint_name: str
    recommended_lora_strength: float
    justification: str
    contact_sheet_path: str | None
    face_backend: str
    clip_backend: str
    checkpoints: list[CheckpointQcMetrics]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_contact_sheet(
    checkpoint_samples: dict[str, dict[str, str]],
    metrics_by_ckpt: dict[str, CheckpointQcMetrics],
    categories: list[str],
    output_path: str | Path,
    tile_size: int = 256,
) -> Path:
    """Create a side-by-side comparison contact sheet across checkpoints (rows) × categories (cols)."""
    ckpts = list(checkpoint_samples.keys())
    header_h = 40
    label_w = 220
    pad = 8
    width = label_w + len(categories) * (tile_size + pad) + pad
    height = header_h + len(ckpts) * (tile_size + pad) + pad

    canvas = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for col_idx, cat in enumerate(categories):
        x = label_w + col_idx * (tile_size + pad) + 6
        draw.text((x, 12), cat, fill=(235, 235, 240), font=font)

    for row_idx, ckpt_path in enumerate(ckpts):
        y = header_h + row_idx * (tile_size + pad)
        m = metrics_by_ckpt[ckpt_path]
        label_lines = [
            m.checkpoint_name[:26],
            f"Step: {m.step}",
            f"Score: {m.composite_score:.3f}",
            f"ID: {m.identity_score:.2f} | Flex: {m.flexibility_score:.2f}",
            f"Diag: {m.diagnosis}",
        ]
        draw.multiline_text((10, y + 20), "\n".join(label_lines), fill=(240, 240, 245), font=font, spacing=6)

        for col_idx, cat in enumerate(categories):
            x = label_w + col_idx * (tile_size + pad)
            img_file = checkpoint_samples[ckpt_path].get(cat)
            if img_file and Path(img_file).exists():
                with Image.open(img_file) as im:
                    thumb = im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x, y))
            else:
                draw.rectangle([x, y, x + tile_size, y + tile_size], outline=(90, 90, 100))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def evaluate_checkpoints(
    *,
    checkpoint_samples: dict[str, dict[str, str]],
    identity_centroid_path: str | Path | None,
    character_name: str,
    trigger_word: str,
    class_word: str,
    workspace_dir: str | Path,
    face_analyzer: FaceAnalyzer | None = None,
    clip_scorer: TextImageScorer | None = None,
    use_gpu_for_face: bool = True,
) -> QcComparisonReport:
    """Score checkpoints on identity consistency, prompt flexibility, and visual quality."""
    if not checkpoint_samples:
        raise ValueError("checkpoint_samples rỗng — cần ít nhất 1 checkpoint có ảnh kiểm thử.")

    analyzer = face_analyzer or build_default_face_analyzer(use_gpu=use_gpu_for_face)
    scorer = clip_scorer or build_default_clip_scorer()
    prompts_by_cat = {p.category: p for p in build_qc_prompt_suite(trigger_word, class_word)}
    categories = list(prompts_by_cat.keys())

    centroid: np.ndarray | None = None
    if identity_centroid_path and Path(identity_centroid_path).exists():
        centroid = np.load(str(identity_centroid_path)).astype(np.float32)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm

    ordered_ckpts = sorted(
        checkpoint_samples.keys(),
        key=lambda p: _extract_step_from_checkpoint_name(Path(p)),
    )

    metrics_list: list[CheckpointQcMetrics] = []
    for ckpt_path in ordered_ckpts:
        cat_files = checkpoint_samples[ckpt_path]
        id_scores: list[float] = []
        flex_scores: list[float] = []
        vq_scores: list[float] = []
        phashes: list[imagehash.ImageHash] = []
        cat_detail: dict[str, dict[str, float]] = {}
        notes_set: list[str] = []

        for cat, img_path in cat_files.items():
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                im_rgb.load()
            phashes.append(imagehash.phash(im_rgb))

            img_bgr = cv2.cvtColor(np.asarray(im_rgb), cv2.COLOR_RGB2BGR)
            obs = analyzer.analyze(img_bgr)
            if obs.embedding is not None and centroid is not None:
                vec = np.asarray(obs.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                vec = vec / norm if norm > 0 else vec
                # Cosine sim in [0.25, 0.90] mapped to [0, 1]
                raw_sim = float(np.clip(np.dot(vec, centroid), -1.0, 1.0))
                id_val = float(np.clip((raw_sim - 0.25) / 0.65, 0.0, 1.0))
            elif obs.face_count == 1:
                id_val = 0.65
            elif obs.face_count > 1:
                id_val = 0.45
                notes_set.append(f"{cat}: phát hiện nhiều khuôn mặt")
            else:
                id_val = 0.25
                notes_set.append(f"{cat}: không nhận diện rõ khuôn mặt")
            id_scores.append(id_val)

            prompt_text = prompts_by_cat[cat].prompt if cat in prompts_by_cat else cat
            clip_val = float(scorer.score(im_rgb, prompt_text))
            if cat != "identity_neutral":
                flex_scores.append(clip_val)

            vq_val, vq_notes = _visual_quality_score(im_rgb)
            vq_scores.append(vq_val)
            notes_set.extend(vq_notes)

            cat_detail[cat] = {
                "identity": round(id_val, 4),
                "prompt_adherence": round(clip_val, 4),
                "visual_quality": round(vq_val, 4),
            }

        # Cross-scene visual diversity: catches memorized/rigid overfit where scenes look identical
        pair_dists: list[float] = []
        for i in range(len(phashes)):
            for j in range(i + 1, len(phashes)):
                pair_dists.append((phashes[i] - phashes[j]) / 64.0)
        diversity = float(np.clip(np.mean(pair_dists) / 0.42, 0.0, 1.0)) if pair_dists else 0.5

        id_mean = float(np.mean(id_scores)) if id_scores else 0.0
        raw_flex = float(np.mean(flex_scores)) if flex_scores else diversity
        flex_combined = float(np.clip(0.75 * raw_flex + 0.25 * diversity, 0.0, 1.0))
        vq_mean = float(np.mean(vq_scores)) if vq_scores else 0.0
        composite = float(0.45 * id_mean + 0.35 * flex_combined + 0.20 * vq_mean)

        if vq_mean < 0.55:
            diag = "ARTIFACT_FRIED"
        elif id_mean < 0.48:
            diag = "UNDERFIT"
        elif flex_combined < 0.48 or diversity < 0.35:
            diag = "OVERFIT_RIGID"
        else:
            diag = "SWEET_SPOT"

        metrics_list.append(
            CheckpointQcMetrics(
                checkpoint_path=ckpt_path,
                checkpoint_name=Path(ckpt_path).name,
                step=_extract_step_from_checkpoint_name(Path(ckpt_path)),
                identity_score=round(id_mean, 4),
                flexibility_score=round(flex_combined, 4),
                cross_scene_diversity=round(diversity, 4),
                visual_quality_score=round(vq_mean, 4),
                composite_score=round(composite, 4),
                diagnosis=diag,
                category_scores=cat_detail,
                notes=sorted(set(notes_set)),
            )
        )

    best = max(
        metrics_list,
        key=lambda m: (m.diagnosis == "SWEET_SPOT", m.composite_score, m.identity_score),
    )
    # Suggest Draw Things LoRA strength: slightly lower if flexibility is tighter
    if best.flexibility_score >= 0.72:
        rec_strength = 0.85
    elif best.flexibility_score >= 0.58:
        rec_strength = 0.80
    else:
        rec_strength = 0.72

    justification = (
        f"Đề xuất `{best.checkpoint_name}` (step {best.step}) vì đạt điểm tổng hợp cao nhất "
        f"(`{best.composite_score:.3f}` — trạng thái `{best.diagnosis}`): giữ độ đồng nhất khuôn mặt tốt "
        f"(`{best.identity_score:.3f}`), khả năng đổi trang phục/biểu cảm/góc máy/bối cảnh linh hoạt "
        f"(`{best.flexibility_score:.3f}`, đa dạng cảnh `{best.cross_scene_diversity:.3f}`) và chất lượng ảnh tự nhiên "
        f"(`{best.visual_quality_score:.3f}`). Khuyến nghị LoRA Strength khởi điểm trên Draw Things là `{rec_strength}`."
    )

    metrics_by_ckpt = {m.checkpoint_path: m for m in metrics_list}
    sheet_path = build_contact_sheet(
        checkpoint_samples={k: checkpoint_samples[k] for k in ordered_ckpts},
        metrics_by_ckpt=metrics_by_ckpt,
        categories=categories,
        output_path=Path(workspace_dir) / "reports" / "checkpoint_comparison_grid.png",
    )

    report = QcComparisonReport(
        character_name=character_name,
        trigger_word=trigger_word,
        recommended_checkpoint_path=best.checkpoint_path,
        recommended_checkpoint_name=best.checkpoint_name,
        recommended_lora_strength=rec_strength,
        justification=justification,
        contact_sheet_path=str(sheet_path),
        face_backend=analyzer.backend_name,
        clip_backend=scorer.backend_name,
        checkpoints=metrics_list,
    )
    save_qc_report(workspace_dir, report)
    return report


def render_qc_report_markdown(report: QcComparisonReport) -> str:
    lines = [
        f"# Báo cáo Giai đoạn 4: Kiểm định Chất lượng & So sánh Checkpoint — `{report.character_name}`",
        "",
        f"## Checkpoint tốt nhất được đề xuất: `{report.recommended_checkpoint_name}`",
        f"- {report.justification}",
        f"- Contact sheet trực quan: `{report.contact_sheet_path}`",
        f"- Bộ chấm điểm: Face=`{report.face_backend}`, Prompt/Flexibility=`{report.clip_backend}`",
        "",
        "## Bảng so sánh giữa các Checkpoint",
        "| Checkpoint | Step | Identity (45%) | Flexibility (35%) | Diversity | Visual Quality (20%) | Tổng điểm | Chẩn đoán |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in report.checkpoints:
        mark = " ⭐" if m.checkpoint_path == report.recommended_checkpoint_path else ""
        lines.append(
            f"| `{m.checkpoint_name}`{mark} | {m.step} | {m.identity_score:.3f} | {m.flexibility_score:.3f} | "
            f"{m.cross_scene_diversity:.3f} | {m.visual_quality_score:.3f} | **{m.composite_score:.3f}** | `{m.diagnosis}` |"
        )
    return "\n".join(lines) + "\n"


def save_qc_report(workspace_dir: str | Path, report: QcComparisonReport) -> tuple[Path, Path]:
    out_dir = Path(workspace_dir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage4_qc_report.json"
    md_path = out_dir / "stage4_qc_report.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_qc_report_markdown(report), encoding="utf-8")
    return json_path, md_path
