"""Stage 3: Training configuration recommender, confirmation gate, resume-safe runner & overfit detector."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import toml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from charlora.stage1_env import FRAMEWORK_SPEC, GpuOptimizationProfile
from charlora.state import RunState, StateManager, stable_dict_hash, utc_now_iso


@dataclass
class TrainingConfig:
    character_name: str
    trigger_word: str
    class_word: str
    architecture: str  # sdxl | flux
    base_model_path: str
    vae_path: str | None
    staged_dataset_dir: str
    output_dir: str
    output_name: str
    logging_dir: str
    # Core LoRA hyperparameters
    network_module: str
    network_dim: int
    network_alpha: int
    learning_rate: float
    text_encoder_lr: float | None
    lr_scheduler: str
    lr_warmup_steps: int
    lr_scheduler_num_cycles: int
    # Batch & schedule
    train_batch_size: int
    gradient_accumulation_steps: int
    max_train_steps: int
    num_repeats: int
    save_every_n_steps: int
    resolution: int
    # Regularization / diffusion settings
    min_snr_gamma: float | None
    noise_offset: float | None
    timestep_sampling: str | None = None
    discrete_flow_shift: float | None = None
    guidance_scale: float | None = None
    # VRAM & precision settings
    optimizer_type: str = "AdamW8bit"
    mixed_precision: str = "fp16"
    save_precision: str = "fp16"
    no_half_vae: bool = True
    gradient_checkpointing: bool = True
    sdpa: bool = True
    cache_latents_to_disk: bool = True
    cache_text_encoder_outputs_to_disk: bool = True
    train_text_encoder: bool = False
    fp8_base: bool = False
    blocks_to_swap: int = 0
    # Optional FLUX component paths
    clip_l_path: str | None = None
    t5xxl_path: str | None = None
    # Resume & reproducibility
    seed: int = 42
    save_state: bool = True
    save_state_on_train_end: bool = True
    resume_from_state: str | None = None
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        # Exclude ephemeral resume path & prose rationale from approval hash
        core = {
            k: v
            for k, v in self.to_dict().items()
            if k not in ("resume_from_state", "rationale")
        }
        return stable_dict_hash(core)


def recommend_training_config(
    *,
    character_name: str,
    trigger_word: str,
    class_word: str,
    approved_image_count: int,
    dataset_readiness_score: int,
    gpu_profile: GpuOptimizationProfile,
    workspace_dir: str | Path,
    base_model_path: str | None = None,
    vae_path: str | None = None,
    clip_l_path: str | None = None,
    t5xxl_path: str | None = None,
) -> TrainingConfig:
    """Automatically recommend Rank, Alpha, LR, Batch Size, and Training Steps."""
    if approved_image_count <= 0:
        raise ValueError("approved_image_count phải lớn hơn 0 để đề xuất cấu hình huấn luyện.")

    arch = gpu_profile.architecture.lower()
    ws = Path(workspace_dir)
    staged_dir = str(ws / "dataset_staged")
    output_dir = str(ws / "checkpoints" / arch)
    logging_dir = str(ws / "logs" / arch)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", character_name.strip().lower()).strip("_") or "character"
    output_name = f"{safe_name}_{arch}_lora"

    effective_batch = max(1, gpu_profile.train_batch_size * gpu_profile.gradient_accumulation_steps)
    rationale: list[str] = []

    if arch == "sdxl":
        default_base = base_model_path or FRAMEWORK_SPEC["base_models"]["sdxl"]["default_repo"]
        default_vae = (
            vae_path
            if vae_path is not None
            else (gpu_profile.vae_name_or_path or FRAMEWORK_SPEC["base_models"]["sdxl"]["vae_fp16_fix"])
        )
        if approved_image_count <= 15:
            rank, alpha = 16, 16
            lr = 8e-5
            target_exposures = 90
            save_every = 200
            rationale.append(
                f"Dataset nhỏ ({approved_image_count} ảnh): dùng Rank=16, Alpha=16 và LR bảo thủ 8e-5 để hạn chế overfit."
            )
        elif approved_image_count <= 35:
            rank, alpha = 32, 16
            lr = 1e-4
            target_exposures = 95
            save_every = 250
            rationale.append(
                f"Dataset chuẩn ({approved_image_count} ảnh): dùng Rank=32, Alpha=16 (tỷ lệ 2:1 giúp giữ chi tiết da chân thực, tránh cháy nét) và LR=1e-4."
            )
        else:
            rank, alpha = 32, 16
            lr = 1e-4
            target_exposures = 80
            save_every = 300
            rationale.append(
                f"Dataset lớn ({approved_image_count} ảnh): dùng Rank=32, Alpha=16 và phân bổ ~80 lượt/ảnh để hội tụ đồng đều."
            )

        if dataset_readiness_score < 70:
            lr = round(lr * 0.8, 7)
            target_exposures = int(target_exposures * 0.85)
            rationale.append(
                f"Điểm sẵn sàng dataset ({dataset_readiness_score}/100) có cảnh báo đa dạng: giảm nhẹ LR ({lr}) và giảm số steps để tránh khóa cứng trang phục/góc mặt."
            )

        raw_steps = int(round((approved_image_count * target_exposures) / effective_batch))
        max_steps = max(800, min(3200, int(round(raw_steps / 100.0) * 100)))
        num_repeats = max(5, min(20, int(math.ceil(200 / approved_image_count))))
        warmup_steps = max(50, int(round(max_steps * 0.08)))
        te_lr = 5e-5 if gpu_profile.train_text_encoder else None
        rationale.append(
            f"Effective batch={effective_batch} ({gpu_profile.train_batch_size}×{gpu_profile.gradient_accumulation_steps}), "
            f"max_train_steps={max_steps} (~{(max_steps * effective_batch) / approved_image_count:.1f} lượt xem/ảnh), "
            f"lưu checkpoint mỗi {save_every} steps vào Google Drive."
        )
        rationale.append(
            "Dùng min_snr_gamma=5.0 + noise_offset=0.03 giúp SDXL giữ độ tương phản ánh sáng tự nhiên cho ảnh chân thực và khung hình video AI."
        )

        return TrainingConfig(
            character_name=character_name,
            trigger_word=trigger_word,
            class_word=class_word,
            architecture="sdxl",
            base_model_path=default_base,
            vae_path=default_vae,
            staged_dataset_dir=staged_dir,
            output_dir=output_dir,
            output_name=output_name,
            logging_dir=logging_dir,
            network_module=FRAMEWORK_SPEC["network_modules"]["sdxl"],
            network_dim=rank,
            network_alpha=alpha,
            learning_rate=lr,
            text_encoder_lr=te_lr,
            lr_scheduler="cosine_with_restarts",
            lr_warmup_steps=warmup_steps,
            lr_scheduler_num_cycles=1,
            train_batch_size=gpu_profile.train_batch_size,
            gradient_accumulation_steps=gpu_profile.gradient_accumulation_steps,
            max_train_steps=max_steps,
            num_repeats=num_repeats,
            save_every_n_steps=save_every,
            resolution=gpu_profile.max_resolution,
            min_snr_gamma=5.0,
            noise_offset=0.03,
            optimizer_type=gpu_profile.optimizer_type,
            mixed_precision=gpu_profile.mixed_precision,
            save_precision=gpu_profile.save_precision,
            no_half_vae=gpu_profile.no_half_vae,
            gradient_checkpointing=gpu_profile.gradient_checkpointing,
            sdpa=gpu_profile.sdpa,
            cache_latents_to_disk=gpu_profile.cache_latents_to_disk,
            cache_text_encoder_outputs_to_disk=gpu_profile.cache_text_encoder_outputs_to_disk,
            train_text_encoder=gpu_profile.train_text_encoder,
            fp8_base=False,
            blocks_to_swap=0,
            rationale=rationale,
        )

    # FLUX.1 config
    default_base = base_model_path or FRAMEWORK_SPEC["base_models"]["flux"]["default_repo"]
    rank = 16 if gpu_profile.gpu_tier in ("t4_15gb", "low_vram") or approved_image_count < 25 else 32
    alpha = 16
    lr = 1e-4 if gpu_profile.optimizer_type != "Adafactor" else 1e-4
    target_exposures = 90 if approved_image_count <= 25 else 75
    raw_steps = int(round((approved_image_count * target_exposures) / effective_batch))
    max_steps = max(1000, min(2600, int(round(raw_steps / 100.0) * 100)))
    save_every = 250
    num_repeats = max(5, min(20, int(math.ceil(200 / approved_image_count))))
    warmup_steps = max(50, int(round(max_steps * 0.05)))
    rationale.append(
        f"FLUX.1 LoRA (DiT-only): Rank={rank}, Alpha={alpha}, LR={lr}, timestep_sampling=sigmoid, discrete_flow_shift=3.1582."
    )
    rationale.append(
        f"Tối ưu VRAM cho {gpu_profile.gpu_tier}: fp8_base={gpu_profile.fp8_base}, blocks_to_swap={gpu_profile.blocks_to_swap}, optimizer={gpu_profile.optimizer_type}."
    )

    return TrainingConfig(
        character_name=character_name,
        trigger_word=trigger_word,
        class_word=class_word,
        architecture="flux",
        base_model_path=default_base,
        vae_path=vae_path,
        staged_dataset_dir=staged_dir,
        output_dir=output_dir,
        output_name=output_name,
        logging_dir=logging_dir,
        network_module=FRAMEWORK_SPEC["network_modules"]["flux"],
        network_dim=rank,
        network_alpha=alpha,
        learning_rate=lr,
        text_encoder_lr=None,
        lr_scheduler="constant_with_warmup",
        lr_warmup_steps=warmup_steps,
        lr_scheduler_num_cycles=1,
        train_batch_size=gpu_profile.train_batch_size,
        gradient_accumulation_steps=gpu_profile.gradient_accumulation_steps,
        max_train_steps=max_steps,
        num_repeats=num_repeats,
        save_every_n_steps=save_every,
        resolution=gpu_profile.max_resolution,
        min_snr_gamma=None,
        noise_offset=None,
        timestep_sampling="sigmoid",
        discrete_flow_shift=3.1582,
        guidance_scale=1.0,
        optimizer_type=gpu_profile.optimizer_type,
        mixed_precision=gpu_profile.mixed_precision,
        save_precision=gpu_profile.save_precision,
        no_half_vae=False,
        gradient_checkpointing=gpu_profile.gradient_checkpointing,
        sdpa=gpu_profile.sdpa,
        cache_latents_to_disk=gpu_profile.cache_latents_to_disk,
        cache_text_encoder_outputs_to_disk=gpu_profile.cache_text_encoder_outputs_to_disk,
        train_text_encoder=False,
        fp8_base=gpu_profile.fp8_base,
        blocks_to_swap=gpu_profile.blocks_to_swap,
        clip_l_path=clip_l_path,
        t5xxl_path=t5xxl_path,
        rationale=rationale,
    )


def write_kohya_dataset_toml(config: TrainingConfig, workspace_dir: str | Path) -> Path:
    """Write official kohya-ss/sd-scripts dataset TOML preserving trigger+class tokens."""
    cfg_dir = Path(workspace_dir) / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    toml_path = cfg_dir / f"dataset_{config.architecture}.toml"

    # keep_tokens preserves "<trigger_word> <class_word>" at the front when shuffling captions.
    # kohya-ss/sd-scripts forbids shuffle_caption=True when caching text encoder outputs.
    te_cached = bool(config.cache_text_encoder_outputs_to_disk and not config.train_text_encoder)
    keep_tokens = len(f"{config.trigger_word} {config.class_word}".split())
    payload = {
        "general": {
            "shuffle_caption": not te_cached,
            "caption_extension": ".txt",
            "keep_tokens": keep_tokens,
            "enable_bucket": True,
            "bucket_reso_steps": 64,
            "bucket_no_upscale": True,
        },
        "datasets": [
            {
                "resolution": config.resolution,
                "batch_size": config.train_batch_size,
                "min_bucket_reso": max(512, config.resolution - 256),
                "max_bucket_reso": config.resolution + 256,
                "subsets": [
                    {
                        "image_dir": config.staged_dataset_dir,
                        "num_repeats": config.num_repeats,
                        "class_tokens": f"{config.trigger_word} {config.class_word}",
                    }
                ],
            }
        ],
    }
    toml_path.write_text(toml.dumps(payload), encoding="utf-8")
    return toml_path


def save_proposed_training_config(
    config: TrainingConfig, workspace_dir: str | Path
) -> tuple[Path, Path, Path]:
    """Save proposed JSON config, Kohya TOML, and Vietnamese review summary before confirmation."""
    cfg_dir = Path(workspace_dir) / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg_dir / f"training_config_{config.architecture}.json"
    md_path = cfg_dir / f"training_config_{config.architecture}_review.md"
    toml_path = write_kohya_dataset_toml(config, workspace_dir)

    json_path.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_training_config_markdown(config), encoding="utf-8")
    return json_path, toml_path, md_path


def render_training_config_markdown(config: TrainingConfig) -> str:
    eff_batch = config.train_batch_size * config.gradient_accumulation_steps
    lines = [
        f"# Đề xuất Cấu hình Huấn luyện ({config.architecture.upper()}) — CHỜ XÁC NHẬN",
        "",
        "> ⚠️ **Nguyên tắc an toàn:** Hệ thống sẽ **không bắt đầu huấn luyện** cho đến khi bạn xác nhận cấu hình này.",
        "",
        "| Tham số | Giá trị đề xuất |",
        "|---|---|",
        f"| Nhân vật / Trigger / Class | `{config.character_name}` / `{config.trigger_word}` / `{config.class_word}` |",
        f"| Kiến trúc & Base Model | `{config.architecture.upper()}` — `{config.base_model_path}` |",
        f"| VAE | `{config.vae_path or 'Mặc định theo checkpoint'}` |",
        f"| Network Module | `{config.network_module}` |",
        f"| LoRA Rank (`network_dim`) | `{config.network_dim}` |",
        f"| LoRA Alpha (`network_alpha`) | `{config.network_alpha}` |",
        f"| Learning Rate (UNet/DiT) | `{config.learning_rate}` |",
        f"| Text Encoder LR | `{config.text_encoder_lr if config.train_text_encoder else 'Đóng băng (cache TE outputs)'}` |",
        f"| LR Scheduler / Warmup | `{config.lr_scheduler}` / `{config.lr_warmup_steps} steps` |",
        f"| Batch Size × Grad Accum | `{config.train_batch_size} × {config.gradient_accumulation_steps}` (Effective = `{eff_batch}`) |",
        f"| Max Train Steps / Save Every | `{config.max_train_steps}` / mỗi `{config.save_every_n_steps}` steps |",
        f"| Resolution | `{config.resolution}px` (bucket enabled) |",
        f"| Precision / Save Precision | `{config.mixed_precision}` / `{config.save_precision}` |",
        f"| Optimizer | `{config.optimizer_type}` |",
        f"| Tối ưu VRAM | `grad_ckpt={config.gradient_checkpointing}`, `sdpa={config.sdpa}`, `cache_latents={config.cache_latents_to_disk}`, `cache_te={config.cache_text_encoder_outputs_to_disk}`, `fp8={config.fp8_base}`, `blocks_to_swap={config.blocks_to_swap}` |",
        f"| Thư mục lưu Checkpoint (Drive) | `{config.output_dir}` (bật `--save_state` để resume) |",
        f"| Config Approval Hash | `{config.config_hash()[:16]}...` |",
        "",
        "## Cơ sở đề xuất",
    ]
    for item in config.rationale:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def confirm_training_config(
    state_mgr: StateManager,
    state: RunState,
    config: TrainingConfig,
    *,
    user_confirmed: bool,
) -> str:
    """Explicit user confirmation gate required before training can launch."""
    if not user_confirmed:
        raise PermissionError(
            "Huấn luyện bị chặn: bạn chưa xác nhận cấu hình (user_confirmed=False). "
            "Hãy kiểm tra báo cáo cấu hình và đặt CONFIRM_TRAINING = True để phê duyệt."
        )
    cfg_hash = config.config_hash()
    state.approved_config_hash = cfg_hash
    state.approved_at = utc_now_iso()
    state_mgr.save(state)
    return cfg_hash


def assert_training_confirmed(state: RunState, config: TrainingConfig) -> None:
    """Verify the current TrainingConfig matches the exact user-approved hash."""
    expected = config.config_hash()
    if not state.approved_config_hash:
        raise PermissionError(
            "Chưa có xác nhận cấu hình huấn luyện trong run_state.json. "
            "Không được phép bắt đầu training trước khi người dùng xác nhận!"
        )
    if state.approved_config_hash != expected:
        raise PermissionError(
            "Cấu hình huấn luyện đã bị thay đổi sau lần xác nhận trước "
            f"(đã duyệt: {state.approved_config_hash[:12]}, hiện tại: {expected[:12]}). "
            "Vui lòng xác nhận lại cấu hình trước khi chạy."
        )


def find_latest_resume_state(output_dir: str | Path) -> Path | None:
    """Locate the latest Kohya *-state directory on Drive for seamless Colab resume."""
    out = Path(output_dir)
    if not out.exists():
        return None
    candidates = [p for p in out.iterdir() if p.is_dir() and p.name.endswith("-state")]
    if not candidates:
        return None

    def _sort_key(p: Path) -> tuple[int, float]:
        match = re.search(r"step(\d+)|(\d+)-state", p.name)
        step_num = int(match.group(1) or match.group(2)) if match else 0
        return (step_num, p.stat().st_mtime)

    candidates.sort(key=_sort_key, reverse=True)
    return candidates[0]


def build_sd_scripts_command(
    config: TrainingConfig,
    *,
    sd_scripts_dir: str | Path = "/content/sd-scripts",
    dataset_toml_path: str | Path,
) -> list[str]:
    """Build verified accelerate + kohya-ss/sd-scripts CLI command for SDXL or FLUX."""
    script_name = FRAMEWORK_SPEC["scripts"][config.architecture]
    script_path = str(Path(sd_scripts_dir) / script_name)

    cmd: list[str] = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_cpu_threads_per_process",
        "2",
        script_path,
        "--pretrained_model_name_or_path",
        config.base_model_path,
        "--dataset_config",
        str(dataset_toml_path),
        "--output_dir",
        config.output_dir,
        "--output_name",
        config.output_name,
        "--save_model_as",
        "safetensors",
        "--logging_dir",
        config.logging_dir,
        "--network_module",
        config.network_module,
        "--network_dim",
        str(config.network_dim),
        "--network_alpha",
        str(config.network_alpha),
        "--learning_rate",
        str(config.learning_rate),
        "--lr_scheduler",
        config.lr_scheduler,
        "--lr_warmup_steps",
        str(config.lr_warmup_steps),
        "--gradient_accumulation_steps",
        str(config.gradient_accumulation_steps),
        "--max_train_steps",
        str(config.max_train_steps),
        "--save_every_n_steps",
        str(config.save_every_n_steps),
        "--optimizer_type",
        config.optimizer_type,
        "--mixed_precision",
        config.mixed_precision,
        "--save_precision",
        config.save_precision,
        "--seed",
        str(config.seed),
        "--max_data_loader_n_workers",
        "2",
        "--persistent_data_loader_workers",
    ]

    if config.lr_scheduler == "cosine_with_restarts":
        cmd += ["--lr_scheduler_num_cycles", str(config.lr_scheduler_num_cycles)]

    if config.optimizer_type.lower() == "adafactor":
        cmd += ["--optimizer_args", "relative_step=False", "scale_parameter=False", "warmup_init=False"]

    if config.gradient_checkpointing:
        cmd.append("--gradient_checkpointing")
    if config.sdpa:
        cmd.append("--sdpa")
    if config.cache_latents_to_disk:
        cmd += ["--cache_latents", "--cache_latents_to_disk", "--vae_batch_size", "1"]
    if config.cache_text_encoder_outputs_to_disk and not config.train_text_encoder:
        cmd += ["--cache_text_encoder_outputs", "--cache_text_encoder_outputs_to_disk"]
        if config.architecture == "sdxl":
            cmd.append("--network_train_unet_only")
    elif config.train_text_encoder and config.text_encoder_lr is not None:
        cmd += ["--text_encoder_lr", str(config.text_encoder_lr)]

    if config.architecture == "sdxl":
        if config.mixed_precision == "fp16" and config.train_batch_size <= 1:
            # Colab Free T4 (12.7GB CPU RAM / 15GB VRAM): --full_fp16 halves UNet from 10.2GB->5.1GB,
            # allowing --lowram to load directly onto GPU (~8.5GB peak) without hitting CPU SIGKILL.
            cmd += ["--full_fp16", "--lowram"]
        if config.vae_path:
            cmd += ["--vae", config.vae_path]
        # madebyollin/sdxl-vae-fp16-fix is specifically engineered to run safely in fp16 without fp32 upcast
        using_fp16_fix_vae = bool(config.vae_path and "fp16-fix" in config.vae_path.lower())
        if config.no_half_vae and not using_fp16_fix_vae:
            cmd.append("--no_half_vae")
        if config.min_snr_gamma is not None:
            cmd += ["--min_snr_gamma", str(config.min_snr_gamma)]
        if config.noise_offset is not None:
            cmd += ["--noise_offset", str(config.noise_offset)]
    else:
        # FLUX.1 specific official flags
        if config.vae_path:
            cmd += ["--ae", config.vae_path]
        if config.clip_l_path:
            cmd += ["--clip_l", config.clip_l_path]
        if config.t5xxl_path:
            cmd += ["--t5xxl", config.t5xxl_path]
        if config.fp8_base:
            cmd.append("--fp8_base")
        if config.blocks_to_swap > 0:
            cmd += ["--blocks_to_swap", str(config.blocks_to_swap)]
        if config.timestep_sampling:
            cmd += ["--timestep_sampling", config.timestep_sampling]
        if config.discrete_flow_shift is not None:
            cmd += ["--discrete_flow_shift", str(config.discrete_flow_shift)]
        if config.guidance_scale is not None:
            cmd += ["--guidance_scale", str(config.guidance_scale)]
        cmd += ["--model_prediction_type", "raw", "--highvram" if config.blocks_to_swap == 0 else "--split_mode"]

    if config.save_state:
        cmd.append("--save_state")
    if config.save_state_on_train_end:
        cmd.append("--save_state_on_train_end")
    if config.resume_from_state:
        cmd += ["--resume", config.resume_from_state]

    return cmd


_LOSS_LINE_RE = re.compile(
    r"(?:steps:\s*\d+%.*?(\d+)/(\d+)|step[=:\s]+(\d+)).*?(?:avr_loss|loss)[=:\s]+([0-9eE.+\-nanNaNinfInf]+)",
    re.IGNORECASE,
)


def parse_training_log_line(line: str) -> tuple[int, float] | None:
    """Extract (step, loss) from kohya-ss/sd-scripts stdout/stderr progress lines."""
    match = _LOSS_LINE_RE.search(line)
    if not match:
        return None
    step_str = match.group(1) or match.group(3)
    loss_str = match.group(4)
    if not step_str:
        return None
    try:
        step = int(step_str)
        loss = float(loss_str)
        return step, loss
    except ValueError:
        return None


def _poll_gpu_snapshot() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "vram_used_mb": float(parts[0]),
            "vram_total_mb": float(parts[1]),
            "gpu_util_pct": float(parts[2]),
            "gpu_temp_c": float(parts[3]),
        }
    except Exception:
        return None


def run_training(
    *,
    state_mgr: StateManager,
    state: RunState,
    config: TrainingConfig,
    dataset_toml_path: str | Path,
    sd_scripts_dir: str | Path = "/content/sd-scripts",
    auto_resume: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute confirmed training run with live loss/GPU telemetry and Drive checkpoint resume."""
    assert_training_confirmed(state, config)

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.logging_dir).mkdir(parents=True, exist_ok=True)

    if auto_resume and not config.resume_from_state:
        latest_state = find_latest_resume_state(config.output_dir)
        if latest_state is not None:
            config.resume_from_state = str(latest_state)
            state.latest_resume_state_dir = str(latest_state)
            state_mgr.save(state)

    cmd = build_sd_scripts_command(
        config,
        sd_scripts_dir=sd_scripts_dir,
        dataset_toml_path=dataset_toml_path,
    )
    if dry_run:
        return {"dry_run": True, "command": cmd, "resume_from_state": config.resume_from_state}

    metrics_path = Path(config.logging_dir) / "training_metrics.jsonl"
    gpu_metrics_path = Path(config.logging_dir) / "gpu_telemetry.jsonl"
    stop_event = threading.Event()

    def _gpu_monitor() -> None:
        while not stop_event.is_set():
            snap = _poll_gpu_snapshot()
            if snap:
                snap["timestamp"] = utc_now_iso()
                with gpu_metrics_path.open("a", encoding="utf-8") as gfh:
                    gfh.write(json.dumps(snap) + "\n")
            stop_event.wait(15.0)

    state_mgr.mark_stage_started(state, "stage3_training")
    monitor_thread = threading.Thread(target=_gpu_monitor, daemon=True)
    monitor_thread.start()

    import os as _os
    proc_env = _os.environ.copy()
    proc_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    seen_steps = 0
    return_code = -1
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=proc_env,
        )
        assert proc.stdout is not None
        with metrics_path.open("a", encoding="utf-8") as mfh:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                print(line, flush=True)
                parsed = parse_training_log_line(line)
                if parsed is not None:
                    step, loss_val = parsed
                    seen_steps = max(seen_steps, step)
                    rec = {"timestamp": utc_now_iso(), "step": step, "loss": loss_val}
                    mfh.write(json.dumps(rec) + "\n")
                    mfh.flush()
        return_code = proc.wait()
    finally:
        stop_event.set()
        monitor_thread.join(timeout=2.0)

    latest_state_after = find_latest_resume_state(config.output_dir)
    if latest_state_after is not None:
        state.latest_resume_state_dir = str(latest_state_after)

    if return_code != 0:
        state_mgr.mark_stage_failed(
            state,
            "stage3_training",
            f"Training process exited with code {return_code} at step {seen_steps}",
        )
        raise RuntimeError(
            f"Huấn luyện dừng với mã lỗi {return_code} (step {seen_steps}). "
            "Nếu Colab bị ngắt kết nối, chỉ cần chạy lại cell này để tự động resume từ state gần nhất trên Drive."
        )

    checkpoints = sorted(str(p) for p in Path(config.output_dir).glob("*.safetensors"))
    summary = {
        "return_code": return_code,
        "last_step": seen_steps,
        "checkpoints_found": checkpoints,
        "metrics_path": str(metrics_path),
        "gpu_telemetry_path": str(gpu_metrics_path),
        "resume_state": state.latest_resume_state_dir,
    }
    state_mgr.mark_stage_completed(state, "stage3_training", summary=summary)
    return summary


@dataclass
class TrainingHealthDiagnosis:
    status: str  # HEALTHY_CONVERGENCE | UNDERFITTING_RISK | OVERFITTING_RISK | INSTABILITY_NAN_SPIKE | INSUFFICIENT_DATA
    total_logged_points: int
    max_step: int
    early_loss_mean: float | None
    mid_loss_mean: float | None
    late_loss_mean: float | None
    loss_drop_ratio: float | None
    effective_exposures_per_image: float | None
    has_nan_or_inf: bool
    findings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_training_health(
    metrics_points: list[dict[str, Any]],
    *,
    approved_image_count: int,
    effective_batch_size: int = 2,
    plot_output_path: str | Path | None = None,
) -> TrainingHealthDiagnosis:
    """Detect overfitting, underfitting, and instability from training loss trajectory."""
    if not metrics_points or len(metrics_points) < 6:
        return TrainingHealthDiagnosis(
            status="INSUFFICIENT_DATA",
            total_logged_points=len(metrics_points),
            max_step=max((int(p["step"]) for p in metrics_points), default=0),
            early_loss_mean=None,
            mid_loss_mean=None,
            late_loss_mean=None,
            loss_drop_ratio=None,
            effective_exposures_per_image=None,
            has_nan_or_inf=False,
            findings=["Chưa đủ điểm log loss để phân tích xu hướng hội tụ."],
            recommendations=["Chạy thêm steps và theo dõi song song bằng ảnh kiểm thử ở Giai đoạn 4."],
        )

    ordered = sorted(metrics_points, key=lambda x: int(x["step"]))
    steps = [int(p["step"]) for p in ordered]
    losses = [float(p["loss"]) for p in ordered]
    has_nan = any(math.isnan(v) or math.isinf(v) for v in losses)

    clean_pairs = [(s, v) for s, v in zip(steps, losses) if not (math.isnan(v) or math.isinf(v))]
    max_step = max(steps)
    exposures = round((max_step * effective_batch_size) / max(approved_image_count, 1), 1)

    if plot_output_path and clean_pairs:
        p_steps = [s for s, _ in clean_pairs]
        p_losses = [v for _, v in clean_pairs]
        window = max(1, min(15, len(p_losses) // 5))
        kernel = np.ones(window) / window
        smooth = np.convolve(p_losses, kernel, mode="valid")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(p_steps, p_losses, alpha=0.35, label="Raw Loss")
        if len(smooth) > 0:
            ax.plot(p_steps[window - 1 :], smooth, linewidth=2.0, label=f"Moving Avg ({window})")
        ax.set_title("Training Loss Trajectory")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        Path(plot_output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_output_path, dpi=130)
        plt.close(fig)

    if has_nan or not clean_pairs:
        return TrainingHealthDiagnosis(
            status="INSTABILITY_NAN_SPIKE",
            total_logged_points=len(ordered),
            max_step=max_step,
            early_loss_mean=None,
            mid_loss_mean=None,
            late_loss_mean=None,
            loss_drop_ratio=None,
            effective_exposures_per_image=exposures,
            has_nan_or_inf=True,
            findings=["Phát hiện NaN/Inf trong loss — dấu hiệu tràn số FP16 hoặc Learning Rate quá cao."],
            recommendations=[
                "Đảm bảo bật --no_half_vae và dùng madebyollin/sdxl-vae-fp16-fix cho SDXL trên T4.",
                "Giảm Learning Rate xuống 50% (ví dụ 5e-5) và resume từ checkpoint sạch trước đó.",
            ],
        )

    vals = np.asarray([v for _, v in clean_pairs], dtype=np.float64)
    n = len(vals)
    seg = max(2, n // 5)
    early_mean = float(vals[:seg].mean())
    mid_mean = float(vals[n // 2 - seg // 2 : n // 2 + max(1, seg // 2)].mean())
    late_mean = float(vals[-seg:].mean())
    drop_ratio = (early_mean - late_mean) / max(early_mean, 1e-8)

    findings: list[str] = []
    recs: list[str] = []

    if float(vals.max()) > early_mean * 3.0 and float(vals[-1]) > early_mean * 1.5:
        status = "INSTABILITY_NAN_SPIKE"
        findings.append("Loss tăng vọt bất thường về cuối quá trình huấn luyện (gradient explosion).")
        recs.append("Giảm Learning Rate và kiểm tra ảnh lỗi/caption cực dài.")
    elif exposures < 40 or drop_ratio < 0.06:
        status = "UNDERFITTING_RISK"
        findings.append(
            f"Dấu hiệu underfitting: loss chỉ giảm {drop_ratio*100:.1f}% (early={early_mean:.4f} -> late={late_mean:.4f}), "
            f"mỗi ảnh mới được học ~{exposures} lượt."
        )
        recs.append("Tiếp tục train thêm steps hoặc kiểm tra lại trigger word / learning rate.")
    elif (late_mean < early_mean * 0.45 and exposures > 110) or exposures > 160:
        status = "OVERFITTING_RISK"
        findings.append(
            f"Dấu hiệu overfitting: loss sụt sâu {drop_ratio*100:.1f}% (early={early_mean:.4f} -> late={late_mean:.4f}) "
            f"với ~{exposures} lượt xem/ảnh — nguy cơ khóa cứng trang phục/bối cảnh hoặc da bị sắc nét giả."
        )
        recs.append(
            "Ưu tiên chọn checkpoint ở giai đoạn giữa (50%–75% tổng steps) trong Giai đoạn 4 Quality Control."
        )
    else:
        status = "HEALTHY_CONVERGENCE"
        findings.append(
            f"Đường cong loss hội tụ ổn định: giảm {drop_ratio*100:.1f}% (early={early_mean:.4f} -> mid={mid_mean:.4f} -> late={late_mean:.4f}), "
            f"~{exposures} lượt xem/ảnh."
        )
        recs.append("Tiếp tục sang Giai đoạn 4 để chấm điểm trực quan & ArcFace giữa các checkpoint.")

    return TrainingHealthDiagnosis(
        status=status,
        total_logged_points=len(ordered),
        max_step=max_step,
        early_loss_mean=round(early_mean, 5),
        mid_loss_mean=round(mid_mean, 5),
        late_loss_mean=round(late_mean, 5),
        loss_drop_ratio=round(drop_ratio, 4),
        effective_exposures_per_image=exposures,
        has_nan_or_inf=False,
        findings=findings,
        recommendations=recs,
    )


def load_metrics_jsonl(metrics_path: str | Path) -> list[dict[str, Any]]:
    path = Path(metrics_path)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
