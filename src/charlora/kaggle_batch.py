"""Hybrid 2-Pass Batch Image Generation for Kaggle 2xT4:
Pass 1: SDXL (RealVisXL V5.0 FP16) + Character LoRA (identity-locked, 2xT4 parallel)
Pass 2: FLUX.1-schnell NF4 Img2Img Refine (pre-encoded text embeds -> 2xT4 parallel)
"""

from __future__ import annotations

import csv
import gc
import json
import multiprocessing as mp
import os
import re
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, plastic skin, airbrushed, cgi, 3d render, deformed hands, extra fingers, "
    "asymmetric eyes, distorted face, oversaturated, watermark, text, lowres, worst quality"
)

DEFAULT_FLUX_CANDIDATES = (
    "vftfnn/flux1-schnell-nf4",
    "magespace/FLUX.1-schnell-bnb-nf4",
    "YuCollection/FLUX.1-schnell-Diffusers",
)


@dataclass
class BatchJob:
    job_id: str
    prompt_id: str
    seed: int
    prompt: str
    flux_prompt: str
    negative_prompt: str
    width: int
    height: int
    use_case: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HybridBatchConfig:
    lora_path: str
    prompts_path: str
    output_dir: str
    sdxl_base_model: str = "SG161222/RealVisXL_V5.0"
    sdxl_vae_model: str = "madebyollin/sdxl-vae-fp16-fix"
    flux_model_id: str = "vftfnn/flux1-schnell-nf4"
    flux_fallback_models: list[str] = field(
        default_factory=lambda: list(DEFAULT_FLUX_CANDIDATES[1:])
    )
    trigger_word: str = "ohwx"
    lora_scale: float = 0.9
    sdxl_steps: int = 30
    sdxl_guidance_scale: float = 6.0
    seeds_per_prompt: int = 2
    base_seed: int = 1000
    enable_flux_refine: bool = True
    flux_strength: float = 0.28
    flux_steps: int = 12
    flux_guidance_scale: float = 0.0
    flux_max_sequence_length: int = 256
    cleanup_sdxl_cache_before_flux: bool = True
    hf_cache_dir: str = "/tmp/hf_cache"
    max_gpus: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_aspect_size(aspect: str | None, default: tuple[int, int] = (896, 1152)) -> tuple[int, int]:
    """Parse 'WxH' string and align both dimensions to multiples of 16 (required by SDXL & FLUX)."""
    if not aspect:
        w, h = default
    else:
        m = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$", str(aspect))
        if not m:
            w, h = default
        else:
            w, h = int(m.group(1)), int(m.group(2))
    w = max(512, (w // 16) * 16)
    h = max(512, (h // 16) * 16)
    return w, h


def strip_trigger_for_flux(prompt: str, trigger_word: str) -> str:
    """Remove SDXL-specific LoRA trigger token from the FLUX prompt while preserving clean natural language."""
    if not trigger_word or not trigger_word.strip():
        return prompt.strip()
    pattern = re.compile(rf"\b{re.escape(trigger_word.strip())}\b", re.IGNORECASE)
    cleaned = pattern.sub("", prompt)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    return cleaned.strip(" ,")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return slug or "prompt"


def load_batch_jobs(
    prompts_path: str | Path,
    *,
    trigger_word: str = "ohwx",
    seeds_per_prompt: int = 2,
    base_seed: int = 1000,
    default_aspect: str = "896x1152",
) -> list[BatchJob]:
    """Load prompts from JSON, CSV, or TXT and expand into deterministic multi-seed BatchJobs."""
    path = Path(prompts_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file prompt: {path}")

    suffix = path.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "prompts" in data:
            data = data["prompts"]
        if not isinstance(data, list):
            raise ValueError("JSON prompt file phải là danh sách object hoặc {'prompts': [...]}.")
        for idx, item in enumerate(data, start=1):
            if isinstance(item, str):
                raw_items.append({"id": f"{idx:02d}_prompt", "prompt": item})
            elif isinstance(item, dict):
                raw_items.append(item)
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("prompt") or "").strip():
                    raw_items.append(dict(row))
    else:
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if line and not line.startswith("#"):
                raw_items.append({"id": f"{idx:02d}_prompt", "prompt": line})

    jobs: list[BatchJob] = []
    for p_idx, item in enumerate(raw_items):
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue
        prompt_id = _slugify(str(item.get("id") or f"{p_idx + 1:02d}_scene"))
        neg = str(item.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT).strip()
        w, h = parse_aspect_size(item.get("aspect") or default_aspect)
        use_case = str(item.get("use_case") or "").strip()

        explicit_seeds = item.get("seeds")
        if isinstance(explicit_seeds, list) and explicit_seeds:
            seeds = [int(s) for s in explicit_seeds]
        elif item.get("seed") is not None and str(item.get("seed")).strip():
            seeds = [int(item["seed"])]
        else:
            seeds = [base_seed + p_idx * 100 + s_idx for s_idx in range(max(1, seeds_per_prompt))]

        flux_prompt = strip_trigger_for_flux(prompt, trigger_word)
        for seed in seeds:
            jobs.append(
                BatchJob(
                    job_id=f"{prompt_id}_s{seed}",
                    prompt_id=prompt_id,
                    seed=seed,
                    prompt=prompt,
                    flux_prompt=flux_prompt,
                    negative_prompt=neg,
                    width=w,
                    height=h,
                    use_case=use_case,
                )
            )
    return jobs


def shard_jobs_round_robin(jobs: list[BatchJob], num_workers: int) -> list[list[BatchJob]]:
    """Split jobs evenly across GPU workers using round-robin so mixed aspect ratios balance well."""
    n = max(1, num_workers)
    shards: list[list[BatchJob]] = [[] for _ in range(n)]
    for idx, job in enumerate(jobs):
        shards[idx % n].append(job)
    return [s for s in shards if s]


def is_valid_image(img: Image.Image) -> bool:
    """Detect NaN/all-black/blank images caused by FP16 overflow."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return bool(np.isfinite(arr).all() and float(arr.std()) > 2.5 and float(arr.mean()) > 1.5)


def _enable_vae_memory_savers(pipe: Any) -> None:
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(getattr(pipe, "vae", None), "enable_slicing"):
        pipe.vae.enable_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    elif hasattr(getattr(pipe, "vae", None), "enable_tiling"):
        pipe.vae.enable_tiling()


def _sdxl_worker(
    gpu_id: int,
    jobs_dicts: list[dict[str, Any]],
    cfg_dict: dict[str, Any],
    sdxl_local_dir: str,
    vae_local_dir: str,
    result_queue: Any,
) -> None:
    """Worker process pinned to one T4 GPU via CUDA_VISIBLE_DEVICES for Pass 1 (RealVisXL V5.0 + LoRA)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HOME"] = cfg_dict["hf_cache_dir"]
    import torch
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    device = "cuda:0"
    torch.cuda.set_device(0)
    dtype = torch.float16

    out_dir = Path(cfg_dict["output_dir"]) / "pass1_sdxl"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    vae = AutoencoderKL.from_pretrained(vae_local_dir, torch_dtype=dtype, local_files_only=True)
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            sdxl_local_dir,
            vae=vae,
            torch_dtype=dtype,
            variant="fp16",
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    except Exception:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            sdxl_local_dir,
            vae=vae,
            torch_dtype=dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    pipe.to(device)
    _enable_vae_memory_savers(pipe)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    lora_path = Path(cfg_dict["lora_path"])
    pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
    print(
        f"[Pass1 GPU {gpu_id}] Loaded RealVisXL + LoRA ({lora_path.name}) in {time.time() - t_load:.1f}s "
        f"| Jobs: {len(jobs_dicts)}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for idx, j in enumerate(jobs_dicts, start=1):
        out_path = out_dir / f"{j['job_id']}.png"
        if out_path.exists() and out_path.stat().st_size > 15_000:
            records.append(
                {"job_id": j["job_id"], "gpu": gpu_id, "pass1_path": str(out_path), "pass1_sec": 0.0, "skipped": True}
            )
            continue

        t0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(int(j["seed"]))
        img = pipe(
            prompt=j["prompt"],
            negative_prompt=j["negative_prompt"],
            width=int(j["width"]),
            height=int(j["height"]),
            num_inference_steps=int(cfg_dict["sdxl_steps"]),
            guidance_scale=float(cfg_dict["sdxl_guidance_scale"]),
            cross_attention_kwargs={"scale": float(cfg_dict["lora_scale"])},
            generator=gen,
        ).images[0]

        if not is_valid_image(img):
            pipe.upcast_vae()
            gen = torch.Generator(device="cpu").manual_seed(int(j["seed"]))
            img = pipe(
                prompt=j["prompt"],
                negative_prompt=j["negative_prompt"],
                width=int(j["width"]),
                height=int(j["height"]),
                num_inference_steps=int(cfg_dict["sdxl_steps"]),
                guidance_scale=float(cfg_dict["sdxl_guidance_scale"]),
                cross_attention_kwargs={"scale": float(cfg_dict["lora_scale"])},
                generator=gen,
            ).images[0]

        img.save(out_path, format="PNG")
        dt = round(time.time() - t0, 2)
        print(
            f"[Pass1 GPU {gpu_id}] ({idx}/{len(jobs_dicts)}) {j['job_id']} "
            f"({j['width']}x{j['height']}) -> {dt}s",
            flush=True,
        )
        records.append(
            {"job_id": j["job_id"], "gpu": gpu_id, "pass1_path": str(out_path), "pass1_sec": dt, "skipped": False}
        )

    del pipe, vae
    gc.collect()
    torch.cuda.empty_cache()
    result_queue.put(records)


def _preencode_flux_prompts(
    flux_repo_dir: str,
    unique_prompts: dict[str, str],
    embeds_cache_path: Path,
    max_sequence_length: int = 256,
) -> str:
    """Encode all unique FLUX prompts once on GPU 0, save embeddings to disk, and free T5-XXL + CLIP-L."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch
    from diffusers import FluxPipeline
    from transformers import BitsAndBytesConfig as TransformersBnbConfig
    from transformers import T5EncoderModel

    t0 = time.time()
    print(
        f"[Pass2 Pre-encode] Loading FLUX text encoders from {flux_repo_dir} "
        f"for {len(unique_prompts)} unique prompts...",
        flush=True,
    )

    t5_cfg_path = Path(flux_repo_dir) / "text_encoder_2" / "config.json"
    t5_prequant = False
    if t5_cfg_path.exists():
        t5_cfg = json.loads(t5_cfg_path.read_text(encoding="utf-8"))
        t5_prequant = "quantization_config" in t5_cfg

    if t5_prequant:
        t5_model = T5EncoderModel.from_pretrained(
            flux_repo_dir,
            subfolder="text_encoder_2",
            torch_dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    else:
        t5_bnb = TransformersBnbConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        t5_model = T5EncoderModel.from_pretrained(
            flux_repo_dir,
            subfolder="text_encoder_2",
            quantization_config=t5_bnb,
            torch_dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

    pipe = FluxPipeline.from_pretrained(
        flux_repo_dir,
        transformer=None,
        vae=None,
        text_encoder_2=t5_model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.to("cuda:0", dtype=torch.float16)

    encoded: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for pid, prompt_text in unique_prompts.items():
            prompt_embeds, pooled_prompt_embeds, _ = pipe.encode_prompt(
                prompt=prompt_text,
                prompt_2=prompt_text,
                device=torch.device("cuda:0"),
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
            )
            if not torch.isfinite(prompt_embeds).all():
                prompt_embeds = torch.nan_to_num(prompt_embeds, nan=0.0, posinf=65000.0, neginf=-65000.0)
            if not torch.isfinite(pooled_prompt_embeds).all():
                pooled_prompt_embeds = torch.nan_to_num(
                    pooled_prompt_embeds, nan=0.0, posinf=65000.0, neginf=-65000.0
                )
            encoded[pid] = {
                "prompt_embeds": prompt_embeds.detach().cpu().to(torch.float16),
                "pooled_prompt_embeds": pooled_prompt_embeds.detach().cpu().to(torch.float16),
            }

    torch.save(encoded, str(embeds_cache_path))
    print(
        f"[Pass2 Pre-encode] Encoded {len(encoded)} prompts in {time.time() - t0:.1f}s -> {embeds_cache_path}",
        flush=True,
    )

    del pipe, t5_model
    gc.collect()
    torch.cuda.empty_cache()
    return str(embeds_cache_path)


def _flux_refine_worker(
    gpu_id: int,
    jobs_dicts: list[dict[str, Any]],
    cfg_dict: dict[str, Any],
    flux_repo_dir: str,
    embeds_cache_path: str,
    result_queue: Any,
) -> None:
    """Worker process pinned to one T4 GPU via CUDA_VISIBLE_DEVICES for Pass 2 (FLUX.1-schnell NF4 Img2Img)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HOME"] = cfg_dict["hf_cache_dir"]
    import torch
    from diffusers import BitsAndBytesConfig as DiffusersBnbConfig
    from diffusers import FluxImg2ImgPipeline, FluxTransformer2DModel

    device = "cuda:0"
    torch.cuda.set_device(0)
    dtype = torch.float16

    pass1_dir = Path(cfg_dict["output_dir"]) / "pass1_sdxl"
    pass2_dir = Path(cfg_dict["output_dir"]) / "pass2_flux"
    pass2_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    embeds_map = torch.load(embeds_cache_path, map_location="cpu", weights_only=True)

    tf_cfg_path = Path(flux_repo_dir) / "transformer" / "config.json"
    is_prequant = False
    if tf_cfg_path.exists():
        tf_cfg = json.loads(tf_cfg_path.read_text(encoding="utf-8"))
        is_prequant = "quantization_config" in tf_cfg

    if is_prequant:
        transformer = FluxTransformer2DModel.from_pretrained(
            flux_repo_dir,
            subfolder="transformer",
            torch_dtype=dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    else:
        bnb_cfg = DiffusersBnbConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        transformer = FluxTransformer2DModel.from_pretrained(
            flux_repo_dir,
            subfolder="transformer",
            quantization_config=bnb_cfg,
            torch_dtype=dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

    pipe = FluxImg2ImgPipeline.from_pretrained(
        flux_repo_dir,
        transformer=transformer,
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    pipe.vae.to(device=device, dtype=dtype)
    _enable_vae_memory_savers(pipe)
    print(
        f"[Pass2 FLUX GPU {gpu_id}] Loaded NF4 transformer + FP16 VAE in {time.time() - t_load:.1f}s "
        f"(VRAM alloc: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB) | Jobs: {len(jobs_dicts)}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for idx, j in enumerate(jobs_dicts, start=1):
        src_path = pass1_dir / f"{j['job_id']}.png"
        dst_path = pass2_dir / f"{j['job_id']}.png"
        if dst_path.exists() and dst_path.stat().st_size > 15_000:
            records.append(
                {"job_id": j["job_id"], "gpu": gpu_id, "pass2_path": str(dst_path), "pass2_sec": 0.0, "skipped": True}
            )
            continue

        t0 = time.time()
        init_img = Image.open(src_path).convert("RGB")
        emb = embeds_map[j["prompt_id"]]
        prompt_embeds = emb["prompt_embeds"].to(device=device, dtype=dtype)
        pooled_prompt_embeds = emb["pooled_prompt_embeds"].to(device=device, dtype=dtype)

        gen = torch.Generator(device="cpu").manual_seed(int(j["seed"]) + 777)
        with torch.inference_mode():
            refined = pipe(
                image=init_img,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                width=int(j["width"]),
                height=int(j["height"]),
                strength=float(cfg_dict["flux_strength"]),
                num_inference_steps=int(cfg_dict["flux_steps"]),
                guidance_scale=float(cfg_dict["flux_guidance_scale"]),
                max_sequence_length=int(cfg_dict["flux_max_sequence_length"]),
                generator=gen,
            ).images[0]

        fallback_used = False
        if not is_valid_image(refined):
            print(
                f"[Pass2 FLUX GPU {gpu_id}] WARNING: invalid/blank output for {j['job_id']}, "
                "falling back to Pass 1 SDXL image.",
                flush=True,
            )
            refined = init_img
            fallback_used = True

        refined.save(dst_path, format="PNG")
        dt = round(time.time() - t0, 2)
        print(
            f"[Pass2 FLUX GPU {gpu_id}] ({idx}/{len(jobs_dicts)}) {j['job_id']} "
            f"(strength={cfg_dict['flux_strength']}, steps={cfg_dict['flux_steps']}) -> {dt}s",
            flush=True,
        )
        records.append(
            {
                "job_id": j["job_id"],
                "gpu": gpu_id,
                "pass2_path": str(dst_path),
                "pass2_sec": dt,
                "skipped": False,
                "fallback_to_pass1": fallback_used,
            }
        )

    del pipe, transformer, embeds_map
    gc.collect()
    torch.cuda.empty_cache()
    result_queue.put(records)


def _download_flux_repo_with_fallback(
    primary_repo: str,
    fallback_repos: list[str],
    cache_dir: str,
) -> tuple[str, str]:
    """Download an ungated pre-quantized FLUX.1-schnell repo with automatic fallback."""
    from huggingface_hub import snapshot_download

    candidates = [primary_repo] + [r for r in fallback_repos if r != primary_repo]
    last_err: Exception | None = None
    for repo_id in candidates:
        try:
            print(f"[Pass2 Download] Trying FLUX repo: {repo_id} ...", flush=True)
            local_dir = snapshot_download(
                repo_id=repo_id,
                cache_dir=cache_dir,
                token=os.environ.get("HF_TOKEN") or None,
            )
            print(f"[Pass2 Download] Ready: {repo_id} -> {local_dir}", flush=True)
            return repo_id, local_dir
        except Exception as exc:
            print(f"[Pass2 Download] Failed {repo_id}: {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"Không tải được mô hình FLUX từ các nguồn {candidates}: {last_err}")


def build_comparison_outputs(
    jobs: list[BatchJob],
    output_dir: str | Path,
    manifest_records: list[dict[str, Any]],
) -> dict[str, str]:
    """Build per-image side-by-side comparison cards, master contact sheet, manifest.json, and output ZIP."""
    out_root = Path(output_dir)
    pass1_dir = out_root / "pass1_sdxl"
    pass2_dir = out_root / "pass2_flux"
    compare_dir = out_root / "compare_pairs"
    compare_dir.mkdir(parents=True, exist_ok=True)

    thumbs: list[Image.Image] = []
    for job in jobs:
        p1 = pass1_dir / f"{job.job_id}.png"
        p2 = pass2_dir / f"{job.job_id}.png"
        if not p1.exists():
            continue
        img1 = Image.open(p1).convert("RGB")
        if p2.exists():
            img2 = Image.open(p2).convert("RGB").resize(img1.size, Image.Resampling.LANCZOS)
            header_h = 44
            canvas = Image.new("RGB", (img1.width * 2 + 12, img1.height + header_h), (18, 18, 22))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 14), f"PASS 1: RealVisXL V5.0 + LoRA | {job.job_id}", fill=(230, 235, 245))
            draw.text(
                (img1.width + 28, 14),
                f"PASS 2: FLUX.1-schnell Refine | {job.width}x{job.height}",
                fill=(130, 245, 195),
            )
            canvas.paste(img1, (0, header_h))
            canvas.paste(img2, (img1.width + 12, header_h))
            pair_path = compare_dir / f"{job.job_id}_compare.jpg"
            canvas.save(pair_path, format="JPEG", quality=92)
            thumb = ImageOps.contain(canvas, (760, 420), Image.Resampling.LANCZOS)
            thumbs.append(thumb)
        else:
            thumb = ImageOps.contain(img1, (380, 420), Image.Resampling.LANCZOS)
            thumbs.append(thumb)

    sheet_path = out_root / "contact_sheet_compare.jpg"
    if thumbs:
        cols = 2
        rows = (len(thumbs) + cols - 1) // cols
        cell_w = max(t.width for t in thumbs)
        cell_h = max(t.height for t in thumbs)
        pad = 16
        sheet = Image.new(
            "RGB",
            (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad),
            (12, 12, 16),
        )
        for idx, thumb in enumerate(thumbs):
            r, c = divmod(idx, cols)
            x = pad + c * (cell_w + pad) + (cell_w - thumb.width) // 2
            y = pad + r * (cell_h + pad) + (cell_h - thumb.height) // 2
            sheet.paste(thumb, (x, y))
        sheet.save(sheet_path, format="JPEG", quality=92)

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_records, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = out_root / "batch_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for sub in ("pass1_sdxl", "pass2_flux", "compare_pairs"):
            sub_dir = out_root / sub
            if sub_dir.exists():
                for file_p in sorted(sub_dir.iterdir()):
                    if file_p.is_file():
                        zf.write(file_p, arcname=f"{sub}/{file_p.name}")
        for extra in (sheet_path, manifest_path):
            if extra.exists():
                zf.write(extra, arcname=extra.name)

    return {
        "contact_sheet": str(sheet_path),
        "manifest": str(manifest_path),
        "zip_archive": str(zip_path),
    }


def run_hybrid_batch(cfg: HybridBatchConfig) -> dict[str, Any]:
    """Execute full Hybrid 2-Pass pipeline across all available GPUs (optimized for Kaggle 2xT4)."""
    import torch
    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = cfg.hf_cache_dir
    Path(cfg.hf_cache_dir).mkdir(parents=True, exist_ok=True)
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = load_batch_jobs(
        cfg.prompts_path,
        trigger_word=cfg.trigger_word,
        seeds_per_prompt=cfg.seeds_per_prompt,
        base_seed=cfg.base_seed,
    )
    if not jobs:
        raise ValueError("Danh sách prompt trống — không có job nào để sinh ảnh.")

    num_gpus = min(max(1, torch.cuda.device_count()), max(1, cfg.max_gpus))
    print(
        f"=== HYBRID BATCH ENGINE | GPUs={num_gpus} | Jobs={len(jobs)} | "
        f"FLUX Refine={cfg.enable_flux_refine} (strength={cfg.flux_strength}, steps={cfg.flux_steps}) ===",
        flush=True,
    )

    t_total = time.time()

    # Step 1: Pre-download SDXL RealVisXL V5.0 + VAE once (skip redundant root single-file checkpoint)
    t_dl1 = time.time()
    sdxl_local_dir = snapshot_download(
        repo_id=cfg.sdxl_base_model,
        cache_dir=cfg.hf_cache_dir,
        ignore_patterns=[
            "*.ckpt",
            "*.bin",
            "*.onnx*",
            "*.pb",
            "*.msgpack",
            "RealVisXL*.safetensors",
            "*_fp32*",
        ],
    )
    vae_local_dir = snapshot_download(
        repo_id=cfg.sdxl_vae_model,
        cache_dir=cfg.hf_cache_dir,
        allow_patterns=["config.json", "*.safetensors"],
    )
    print(f"[Pass1 Download] SDXL + VAE ready in {time.time() - t_dl1:.1f}s", flush=True)

    # Step 2: Run Pass 1 (SDXL + LoRA) in parallel across GPUs
    shards = shard_jobs_round_robin(jobs, num_gpus)
    ctx = mp.get_context("spawn")
    q1 = ctx.Queue()
    procs1 = []
    for gpu_id, shard in enumerate(shards):
        p = ctx.Process(
            target=_sdxl_worker,
            args=(
                gpu_id,
                [j.to_dict() for j in shard],
                cfg.to_dict(),
                sdxl_local_dir,
                vae_local_dir,
                q1,
            ),
        )
        p.start()
        procs1.append(p)

    pass1_records: dict[str, dict[str, Any]] = {}
    for _ in procs1:
        for rec in q1.get():
            pass1_records[rec["job_id"]] = rec
    for p in procs1:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Pass 1 SDXL worker exited with code {p.exitcode}")

    if cfg.cleanup_sdxl_cache_before_flux and cfg.enable_flux_refine:
        free_gb = shutil.disk_usage(cfg.hf_cache_dir).free / (1024**3)
        if free_gb < 28.0:
            print(
                f"[Disk Guard] Free space {free_gb:.1f} GB < 28 GB — clearing SDXL HF cache before FLUX download...",
                flush=True,
            )
            shutil.rmtree(cfg.hf_cache_dir, ignore_errors=True)
            Path(cfg.hf_cache_dir).mkdir(parents=True, exist_ok=True)

    # Step 3: Run Pass 2 (FLUX.1-schnell NF4 Img2Img Refine)
    pass2_records: dict[str, dict[str, Any]] = {}
    used_flux_repo: str | None = None
    if cfg.enable_flux_refine:
        used_flux_repo, flux_local_dir = _download_flux_repo_with_fallback(
            cfg.flux_model_id,
            cfg.flux_fallback_models,
            cfg.hf_cache_dir,
        )
        unique_prompts = {j.prompt_id: j.flux_prompt for j in jobs}
        embeds_cache_path = Path("/tmp/flux_prompt_embeds.pt")

        # Run pre-encoding in a short-lived isolated process so GPU 0 VRAM is 100% released before spawning workers
        p_enc = ctx.Process(
            target=_preencode_flux_prompts,
            args=(flux_local_dir, unique_prompts, embeds_cache_path, cfg.flux_max_sequence_length),
        )
        p_enc.start()
        p_enc.join()
        if p_enc.exitcode != 0:
            raise RuntimeError(f"FLUX prompt pre-encoding failed with exit code {p_enc.exitcode}")

        q2 = ctx.Queue()
        procs2 = []
        for gpu_id, shard in enumerate(shards):
            p = ctx.Process(
                target=_flux_refine_worker,
                args=(
                    gpu_id,
                    [j.to_dict() for j in shard],
                    cfg.to_dict(),
                    flux_local_dir,
                    str(embeds_cache_path),
                    q2,
                ),
            )
            p.start()
            procs2.append(p)
            if gpu_id + 1 < len(shards):
                time.sleep(8)

        for _ in procs2:
            for rec in q2.get():
                pass2_records[rec["job_id"]] = rec
        for p in procs2:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Pass 2 FLUX worker exited with code {p.exitcode}")

    # Step 4: Merge manifest & build comparison grids + ZIP
    manifest: list[dict[str, Any]] = []
    for job in jobs:
        row = job.to_dict()
        row.update(pass1_records.get(job.job_id, {}))
        row.update(pass2_records.get(job.job_id, {}))
        manifest.append(row)

    artifacts = build_comparison_outputs(jobs, out_root, manifest)
    summary = {
        "total_jobs": len(jobs),
        "gpus_used": num_gpus,
        "flux_repo_used": used_flux_repo,
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "artifacts": artifacts,
    }
    (out_root / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== COMPLETED ALL {len(jobs)} IMAGES IN {summary['total_elapsed_sec']}s ===", flush=True)
    return summary
