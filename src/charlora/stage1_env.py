"""Stage 1: Environment inspection, framework selection, and GPU optimization profiles."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GpuInfo:
    available: bool = False
    name: str = "None (CPU-only)"
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    cuda_version: str | None = None
    driver_version: str | None = None
    compute_capability: tuple[int, int] | None = None
    supports_bf16: bool = False
    tier: str = "cpu"  # cpu | low_vram | t4_15gb | l4_24gb | a100_40gb | high_vram_80gb


@dataclass
class EnvironmentReport:
    is_colab: bool
    os_info: str
    python_version: str
    pytorch_version: str | None
    pytorch_cuda_version: str | None
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    disk_local_total_gb: float
    disk_local_free_gb: float
    drive_mounted: bool
    disk_drive_free_gb: float | None
    gpu: GpuInfo
    installed_packages: dict[str, str | None] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GpuOptimizationProfile:
    architecture: str  # sdxl | flux
    gpu_tier: str
    supported: bool
    recommended: bool
    mixed_precision: str  # fp16 | bf16 | no
    save_precision: str  # fp16 | bf16
    vae_name_or_path: str | None
    no_half_vae: bool
    optimizer_type: str  # AdamW8bit | Adafactor | AdamW
    train_batch_size: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool
    sdpa: bool
    cache_latents_to_disk: bool
    cache_text_encoder_outputs_to_disk: bool
    train_text_encoder: bool
    max_resolution: int
    fp8_base: bool = False
    blocks_to_swap: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FRAMEWORK_SPEC: dict[str, Any] = {
    "name": "kohya-ss/sd-scripts",
    "repo_url": "https://github.com/kohya-ss/sd-scripts.git",
    "branch": "main",
    "scripts": {
        "sdxl": "sdxl_train_network.py",
        "flux": "flux_train_network.py",
    },
    "network_modules": {
        "sdxl": "networks.lora",
        "flux": "networks.lora_flux",
    },
    "base_models": {
        "sdxl": {
            "default_repo": "stabilityai/stable-diffusion-xl-base-1.0",
            "default_file": "sd_xl_base_1.0.safetensors",
            "vae_fp16_fix": "madebyollin/sdxl-vae-fp16-fix",
            "license": "CreativeML Open RAIL++-M (thương mại thân thiện)",
        },
        "flux": {
            "default_repo": "black-forest-labs/FLUX.1-dev",
            "license": "FLUX.1 [dev] Non-Commercial License (lưu ý điều khoản thương mại)",
        },
    },
    "draw_things_compatibility": (
        "Xuất chuẩn Kohya .safetensors (lora_unet_*/lora_te1_*/lora_te2_* cho SDXL; "
        "lora_unet_double_blocks_*/single_blocks_* cho FLUX), import trực tiếp vào "
        "Draw Things trên Mac mini Apple Silicon 32GB RAM."
    ),
}


def _read_ram_gb() -> tuple[float, float]:
    """Read total and available RAM in GiB from /proc/meminfo on Linux."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                num = parts[1].strip().split()[0]
                if num.isdigit():
                    vals[key] = int(num)
        total_kb = vals.get("MemTotal", 0)
        avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
        return round(total_kb / (1024**2), 2), round(avail_kb / (1024**2), 2)
    return 0.0, 0.0


def _disk_gb(path: str | Path) -> tuple[float, float]:
    usage = shutil.disk_usage(str(path))
    return round(usage.total / (1024**3), 2), round(usage.free / (1024**3), 2)


def _classify_gpu_tier(name: str, vram_gb: float, available: bool) -> str:
    if not available or vram_gb <= 0:
        return "cpu"
    lower = name.lower()
    if vram_gb >= 70:
        return "high_vram_80gb"
    if "a100" in lower or vram_gb >= 36:
        return "a100_40gb"
    if "l4" in lower or "3090" in lower or "4090" in lower or vram_gb >= 21:
        return "l4_24gb"
    if "t4" in lower or "v100" in lower or vram_gb >= 14:
        return "t4_15gb"
    return "low_vram"


def _query_nvidia_smi() -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return None
        return {
            "name": parts[0],
            "vram_total_gb": round(float(parts[1]) / 1024.0, 2),
            "vram_free_gb": round(float(parts[2]) / 1024.0, 2),
            "driver_version": parts[3],
        }
    except Exception:
        return None


def _package_version(import_name: str, dist_name: str | None = None) -> str | None:
    if importlib.util.find_spec(import_name) is None:
        return None
    try:
        from importlib import metadata

        return metadata.version(dist_name or import_name)
    except Exception:
        try:
            mod = __import__(import_name)
            return str(getattr(mod, "__version__", "installed"))
        except Exception:
            return "installed"


def detect_gpu_info() -> tuple[GpuInfo, str | None, str | None]:
    """Inspect CUDA GPU via PyTorch and nvidia-smi without assuming torch is installed."""
    torch_version: str | None = None
    torch_cuda: str | None = None
    gpu = GpuInfo()

    smi = _query_nvidia_smi()
    if smi:
        gpu.available = True
        gpu.name = smi["name"]
        gpu.vram_total_gb = smi["vram_total_gb"]
        gpu.vram_free_gb = smi["vram_free_gb"]
        gpu.driver_version = smi["driver_version"]

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore

            torch_version = str(torch.__version__)
            torch_cuda = torch.version.cuda
            if torch.cuda.is_available():
                gpu.available = True
                props = torch.cuda.get_device_properties(0)
                gpu.name = props.name
                gpu.vram_total_gb = round(props.total_memory / (1024**3), 2)
                try:
                    free_b, _ = torch.cuda.mem_get_info(0)
                    gpu.vram_free_gb = round(free_b / (1024**3), 2)
                except Exception:
                    pass
                gpu.cuda_version = torch_cuda
                gpu.compute_capability = (int(props.major), int(props.minor))
                gpu.supports_bf16 = bool(
                    props.major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                )
        except Exception:
            pass

    if gpu.available and gpu.compute_capability is None:
        # Infer bf16 hardware capability when nvidia-smi exists without torch
        lower = gpu.name.lower()
        gpu.supports_bf16 = any(
            token in lower for token in ("a100", "l4", "h100", "a10", "3090", "4090", "5090")
        )

    gpu.tier = _classify_gpu_tier(gpu.name, gpu.vram_total_gb, gpu.available)
    return gpu, torch_version, torch_cuda


def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def inspect_environment(
    local_work_path: str | Path = ".",
    drive_path: str | Path | None = "/content/drive/MyDrive",
) -> EnvironmentReport:
    """Inspect GPU, CUDA, VRAM, RAM, Disk, Python, PyTorch and installed libraries."""
    is_colab = _module_exists("google.colab") or (
        Path("/content").exists() and "COLAB_RELEASE_TAG" in os.environ
    )
    gpu, torch_version, torch_cuda = detect_gpu_info()
    ram_total, ram_avail = _read_ram_gb()
    local_total, local_free = _disk_gb(local_work_path)

    drive_mounted = False
    drive_free: float | None = None
    if drive_path and Path(drive_path).exists():
        drive_mounted = True
        _, drive_free = _disk_gb(drive_path)

    check_pkgs = [
        ("PIL", "pillow"),
        ("numpy", "numpy"),
        ("cv2", "opencv-python-headless"),
        ("imagehash", "imagehash"),
        ("safetensors", "safetensors"),
        ("matplotlib", "matplotlib"),
        ("toml", "toml"),
        ("torch", "torch"),
        ("accelerate", "accelerate"),
        ("diffusers", "diffusers"),
        ("transformers", "transformers"),
        ("bitsandbytes", "bitsandbytes"),
        ("insightface", "insightface"),
        ("open_clip", "open-clip-torch"),
    ]
    installed = {imp: _package_version(imp, dist) for imp, dist in check_pkgs}

    warnings: list[str] = []
    if not gpu.available:
        warnings.append(
            "Không phát hiện GPU NVIDIA/CUDA. Môi trường hiện tại chỉ phù hợp kiểm thử CPU, "
            "không thể huấn luyện LoRA thực tế. Hãy chạy trên Google Colab GPU (ví dụ T4 miễn phí)."
        )
    elif gpu.tier == "t4_15gb":
        warnings.append(
            "Phát hiện GPU T4 (~15GB VRAM, kiến trúc Turing không hỗ trợ bf16 gốc): "
            "đã tự động chọn fp16 + SDXL VAE fp16-fix và bật tối ưu VRAM."
        )
    if local_free < 20.0:
        warnings.append(
            f"Dung lượng đĩa cục bộ trống thấp ({local_free:.1f} GB). "
            "SDXL cần ít nhất ~15-20 GB trống (model nền + cache + checkpoint); FLUX cần ~35+ GB."
        )
    if is_colab and not drive_mounted:
        warnings.append("Google Drive chưa được mount. Hãy mount Drive ở Giai đoạn 2 để lưu checkpoint an toàn.")

    return EnvironmentReport(
        is_colab=is_colab,
        os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        python_version=platform.python_version(),
        pytorch_version=torch_version,
        pytorch_cuda_version=torch_cuda,
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_local_total_gb=local_total,
        disk_local_free_gb=local_free,
        drive_mounted=drive_mounted,
        disk_drive_free_gb=drive_free,
        gpu=gpu,
        installed_packages=installed,
        warnings=warnings,
    )


def select_gpu_profile(
    env: EnvironmentReport,
    architecture: str = "sdxl",
) -> GpuOptimizationProfile:
    """Select safe, VRAM-optimized training profile strictly for detected GPU (never auto-upgrades)."""
    arch = architecture.lower().strip()
    if arch not in ("sdxl", "flux"):
        raise ValueError(f"Unsupported architecture '{architecture}'. Expected 'sdxl' or 'flux'.")

    tier = env.gpu.tier
    bf16_ok = env.gpu.supports_bf16

    if tier == "cpu":
        return GpuOptimizationProfile(
            architecture=arch,
            gpu_tier="cpu",
            supported=False,
            recommended=False,
            mixed_precision="no",
            save_precision="fp16",
            vae_name_or_path="madebyollin/sdxl-vae-fp16-fix" if arch == "sdxl" else None,
            no_half_vae=True,
            optimizer_type="AdamW",
            train_batch_size=1,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            sdpa=True,
            cache_latents_to_disk=True,
            cache_text_encoder_outputs_to_disk=True,
            train_text_encoder=False,
            max_resolution=1024,
            notes=[
                "Chế độ CPU-only: chỉ hỗ trợ dry-run, kiểm định dataset, sinh cấu hình và kiểm định export.",
                "Chuyển sang Google Colab GPU (Runtime -> Change runtime type -> T4 GPU miễn phí) để huấn luyện.",
            ],
        )

    if arch == "sdxl":
        if tier in ("low_vram", "t4_15gb"):
            return GpuOptimizationProfile(
                architecture="sdxl",
                gpu_tier=tier,
                supported=True,
                recommended=True,
                mixed_precision="fp16",
                save_precision="fp16",
                vae_name_or_path="madebyollin/sdxl-vae-fp16-fix",
                no_half_vae=True,
                optimizer_type="AdamW8bit",
                train_batch_size=1,
                gradient_accumulation_steps=2,
                gradient_checkpointing=True,
                sdpa=True,
                cache_latents_to_disk=True,
                cache_text_encoder_outputs_to_disk=True,
                train_text_encoder=False,
                max_resolution=1024 if tier == "t4_15gb" else 768,
                notes=[
                    "Tối ưu chuyên biệt cho Colab Free T4 (15GB VRAM): dùng fp16 + sdxl-vae-fp16-fix để tránh NaN.",
                    "Bật cache_latents_to_disk + cache_text_encoder_outputs_to_disk giúp tiết kiệm ~4-5GB VRAM.",
                    "Đóng băng Text Encoder ở lần chạy đầu giúp tránh OOM trên T4 và giảm overfit khuôn mặt/trang phục.",
                ],
            )
        if tier == "l4_24gb":
            return GpuOptimizationProfile(
                architecture="sdxl",
                gpu_tier=tier,
                supported=True,
                recommended=True,
                mixed_precision="bf16" if bf16_ok else "fp16",
                save_precision="fp16",
                vae_name_or_path="madebyollin/sdxl-vae-fp16-fix",
                no_half_vae=True,
                optimizer_type="AdamW8bit",
                train_batch_size=2,
                gradient_accumulation_steps=1,
                gradient_checkpointing=True,
                sdpa=True,
                cache_latents_to_disk=True,
                cache_text_encoder_outputs_to_disk=True,
                train_text_encoder=False,
                max_resolution=1024,
                notes=[
                    "L4 24GB chạy SDXL rất ổn định ở 1024x1024 với bf16 và batch_size=2.",
                    "Vẫn lưu trọng số LoRA ở fp16 để tối ưu dung lượng và tương thích Draw Things trên Mac mini.",
                ],
            )
        # a100_40gb or high_vram_80gb
        return GpuOptimizationProfile(
            architecture="sdxl",
            gpu_tier=tier,
            supported=True,
            recommended=True,
            mixed_precision="bf16" if bf16_ok else "fp16",
            save_precision="fp16",
            vae_name_or_path="madebyollin/sdxl-vae-fp16-fix",
            no_half_vae=True,
            optimizer_type="AdamW8bit",
            train_batch_size=2,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            sdpa=True,
            cache_latents_to_disk=True,
            cache_text_encoder_outputs_to_disk=True,
            train_text_encoder=False,
            max_resolution=1024,
            notes=[
                "GPU VRAM lớn (40GB+): tốc độ huấn luyện SDXL rất nhanh với bf16.",
            ],
        )

    # FLUX.1 architecture
    if tier in ("low_vram", "t4_15gb"):
        return GpuOptimizationProfile(
            architecture="flux",
            gpu_tier=tier,
            supported=(tier == "t4_15gb"),
            recommended=False,
            mixed_precision="fp16",
            save_precision="fp16",
            vae_name_or_path=None,
            no_half_vae=False,
            optimizer_type="Adafactor",
            train_batch_size=1,
            gradient_accumulation_steps=2,
            gradient_checkpointing=True,
            sdpa=True,
            cache_latents_to_disk=True,
            cache_text_encoder_outputs_to_disk=True,
            train_text_encoder=False,
            max_resolution=768,
            fp8_base=True,
            blocks_to_swap=20,
            notes=[
                "CẢNH BÁO VRAM: FLUX.1 trên Colab Free T4 (15GB, không hỗ trợ bf16 gốc) rất chật và chậm do phải bật fp8_base + blocks_to_swap=20 + Adafactor + 768px.",
                "Khuyến nghị ưu tiên SDXL cho lần huấn luyện đầu tiên trên T4 miễn phí (không cần nâng cấp GPU trả phí).",
                "Lưu ý giấy phép: FLUX.1 [dev] là Non-Commercial License.",
            ],
        )
    if tier == "l4_24gb":
        return GpuOptimizationProfile(
            architecture="flux",
            gpu_tier=tier,
            supported=True,
            recommended=True,
            mixed_precision="bf16" if bf16_ok else "fp16",
            save_precision="bf16" if bf16_ok else "fp16",
            vae_name_or_path=None,
            no_half_vae=False,
            optimizer_type="Adafactor",
            train_batch_size=1,
            gradient_accumulation_steps=2,
            gradient_checkpointing=True,
            sdpa=True,
            cache_latents_to_disk=True,
            cache_text_encoder_outputs_to_disk=True,
            train_text_encoder=False,
            max_resolution=1024,
            fp8_base=True,
            blocks_to_swap=10,
            notes=[
                "L4 24GB hỗ trợ FLUX.1 LoRA tốt ở 1024x1024 nhờ bf16 + fp8_base + blocks_to_swap=10 + cache TE.",
                "Lưu ý giấy phép: FLUX.1 [dev] là Non-Commercial License.",
            ],
        )
    return GpuOptimizationProfile(
        architecture="flux",
        gpu_tier=tier,
        supported=True,
        recommended=True,
        mixed_precision="bf16" if bf16_ok else "fp16",
        save_precision="bf16" if bf16_ok else "fp16",
        vae_name_or_path=None,
        no_half_vae=False,
        optimizer_type="AdamW8bit",
        train_batch_size=1,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        sdpa=True,
        cache_latents_to_disk=True,
        cache_text_encoder_outputs_to_disk=True,
        train_text_encoder=False,
        max_resolution=1024,
        fp8_base=True,
        blocks_to_swap=0,
        notes=[
            "GPU 40GB+ chạy FLUX.1 LoRA tốc độ cao ở 1024x1024 với bf16.",
            "Lưu ý giấy phép: FLUX.1 [dev] là Non-Commercial License.",
        ],
    )


def build_colab_setup_commands(sd_scripts_dir: str = "/content/sd-scripts") -> list[str]:
    """Return ordered, official-doc-verified setup commands for Google Colab (keeps Colab CUDA PyTorch)."""
    return [
        f"test -d {sd_scripts_dir} || git clone --depth 1 -b {FRAMEWORK_SPEC['branch']} {FRAMEWORK_SPEC['repo_url']} {sd_scripts_dir}",
        f"pip install --quiet --no-deps -r {sd_scripts_dir}/requirements.txt || pip install --quiet -r {sd_scripts_dir}/requirements.txt",
        "pip install --quiet accelerate>=0.33.0 diffusers>=0.31.0 transformers>=4.44.0 peft>=0.12.0 bitsandbytes>=0.43.0 safetensors>=0.4.3 toml einops timm imagehash opencv-python-headless",
        "pip install --quiet insightface>=0.7.3 onnxruntime-gpu>=1.18.0 open-clip-torch>=2.26.1",
    ]


def render_environment_markdown(
    env: EnvironmentReport,
    sdxl_profile: GpuOptimizationProfile,
    flux_profile: GpuOptimizationProfile,
) -> str:
    """Render Stage 1 environment report in Vietnamese Markdown."""
    lines = [
        "# Báo cáo Giai đoạn 1: Môi trường & Tối ưu Tài nguyên",
        "",
        "## 1. Thông số phần cứng & phần mềm thực tế",
        "| Thành phần | Giá trị phát hiện |",
        "|---|---|",
        f"| Môi trường Colab | `{'Có' if env.is_colab else 'Không (Linux/Local)'}` |",
        f"| Hệ điều hành | `{env.os_info}` |",
        f"| Python | `{env.python_version}` |",
        f"| PyTorch | `{env.pytorch_version or 'Chưa cài'}` (CUDA: `{env.pytorch_cuda_version or 'N/A'}`) |",
        f"| GPU | `{env.gpu.name}` (Tier: `{env.gpu.tier}`) |",
        f"| VRAM | `{env.gpu.vram_total_gb:.2f} GB` (Trống: `{env.gpu.vram_free_gb:.2f} GB`) |",
        f"| Hỗ trợ BF16 phần cứng | `{'Có' if env.gpu.supports_bf16 else 'Không (dùng FP16)'}` |",
        f"| CPU / RAM | `{env.cpu_count} vCPU` / `{env.ram_total_gb:.2f} GB` (Khả dụng: `{env.ram_available_gb:.2f} GB`) |",
        f"| Ổ đĩa cục bộ | `{env.disk_local_total_gb:.2f} GB` (Trống: `{env.disk_local_free_gb:.2f} GB`) |",
        f"| Google Drive | `{'Đã gắn' if env.drive_mounted else 'Chưa gắn'}`"
        + (f" (Trống: `{env.disk_drive_free_gb:.2f} GB`)" if env.disk_drive_free_gb is not None else "")
        + " |",
        "",
        "## 2. Framework huấn luyện được chọn",
        f"- **Framework:** `{FRAMEWORK_SPEC['name']}` (nhánh `{FRAMEWORK_SPEC['branch']}`)",
        f"- **SDXL script:** `{FRAMEWORK_SPEC['scripts']['sdxl']}` (`{FRAMEWORK_SPEC['network_modules']['sdxl']}`)",
        f"- **FLUX script:** `{FRAMEWORK_SPEC['scripts']['flux']}` (`{FRAMEWORK_SPEC['network_modules']['flux']}`)",
        f"- **Tương thích Draw Things:** {FRAMEWORK_SPEC['draw_things_compatibility']}",
        "",
        "## 3. Hồ sơ tối ưu đề xuất theo GPU hiện tại",
        "### SDXL (Ưu tiên cho lần thử nghiệm đầu tiên)",
        f"- Khả thi: `{'Có' if sdxl_profile.supported else 'Không'}` | Precision: `{sdxl_profile.mixed_precision}` | Optimizer: `{sdxl_profile.optimizer_type}` | Batch: `{sdxl_profile.train_batch_size}` × GradAccum `{sdxl_profile.gradient_accumulation_steps}` | Max Res: `{sdxl_profile.max_resolution}px`",
    ]
    for note in sdxl_profile.notes:
        lines.append(f"  - {note}")
    lines += [
        "",
        "### FLUX.1 (Tùy chọn nâng cao)",
        f"- Khả thi: `{'Có' if flux_profile.supported else 'Không'}` | Khuyến nghị trên GPU này: `{'Có' if flux_profile.recommended else 'Cần cân nhắc VRAM'}` | Precision: `{flux_profile.mixed_precision}` | fp8_base: `{flux_profile.fp8_base}` | blocks_to_swap: `{flux_profile.blocks_to_swap}` | Optimizer: `{flux_profile.optimizer_type}`",
    ]
    for note in flux_profile.notes:
        lines.append(f"  - {note}")

    if env.warnings:
        lines += ["", "## 4. Cảnh báo môi trường"]
        for w in env.warnings:
            lines.append(f"- ⚠️ {w}")

    return "\n".join(lines) + "\n"


def save_environment_report(
    workspace_dir: str | Path,
    env: EnvironmentReport,
    sdxl_profile: GpuOptimizationProfile,
    flux_profile: GpuOptimizationProfile,
) -> tuple[Path, Path]:
    out_dir = Path(workspace_dir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage1_environment.json"
    md_path = out_dir / "stage1_environment.md"

    payload = {
        "environment": env.to_dict(),
        "framework": FRAMEWORK_SPEC,
        "profiles": {
            "sdxl": sdxl_profile.to_dict(),
            "flux": flux_profile.to_dict(),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(
        render_environment_markdown(env, sdxl_profile, flux_profile), encoding="utf-8"
    )
    return json_path, md_path
