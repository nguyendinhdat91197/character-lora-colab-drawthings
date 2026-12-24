"""Tests for Stage 1: Environment inspection and GPU resource optimization."""

from pathlib import Path

from charlora.stage1_env import (
    EnvironmentReport,
    GpuInfo,
    build_colab_setup_commands,
    inspect_environment,
    save_environment_report,
    select_gpu_profile,
)


def _mock_env(gpu: GpuInfo) -> EnvironmentReport:
    return EnvironmentReport(
        is_colab=True,
        os_info="Linux x86_64",
        python_version="3.12.16",
        pytorch_version="2.5.1",
        pytorch_cuda_version="12.4",
        cpu_count=4,
        ram_total_gb=12.7,
        ram_available_gb=11.0,
        disk_local_total_gb=100.0,
        disk_local_free_gb=65.0,
        drive_mounted=True,
        disk_drive_free_gb=80.0,
        gpu=gpu,
    )


def test_real_vm_environment_inspection(tmp_path: Path) -> None:
    env = inspect_environment(local_work_path=tmp_path, drive_path=None)
    assert env.python_version.startswith("3.")
    assert env.ram_total_gb > 0
    assert env.disk_local_free_gb > 0
    sdxl_p = select_gpu_profile(env, "sdxl")
    flux_p = select_gpu_profile(env, "flux")
    j_path, m_path = save_environment_report(tmp_path, env, sdxl_p, flux_p)
    assert j_path.exists()
    assert m_path.exists()
    assert "kohya-ss/sd-scripts" in m_path.read_text(encoding="utf-8")


def test_colab_free_t4_profiles() -> None:
    t4 = GpuInfo(
        available=True,
        name="Tesla T4",
        vram_total_gb=15.0,
        vram_free_gb=14.6,
        cuda_version="12.4",
        compute_capability=(7, 5),
        supports_bf16=False,
        tier="t4_15gb",
    )
    env = _mock_env(t4)

    sdxl = select_gpu_profile(env, "sdxl")
    assert sdxl.supported is True
    assert sdxl.recommended is True
    assert sdxl.mixed_precision == "fp16"
    assert sdxl.no_half_vae is True
    assert sdxl.vae_name_or_path == "madebyollin/sdxl-vae-fp16-fix"
    assert sdxl.gradient_checkpointing is True
    assert sdxl.cache_latents_to_disk is True
    assert sdxl.cache_text_encoder_outputs_to_disk is True
    assert sdxl.train_batch_size == 1
    assert sdxl.gradient_accumulation_steps == 2

    flux = select_gpu_profile(env, "flux")
    assert flux.supported is True
    assert flux.recommended is False
    assert flux.fp8_base is True
    assert flux.blocks_to_swap == 20
    assert flux.optimizer_type == "Adafactor"


def test_l4_and_a100_profiles() -> None:
    l4 = GpuInfo(
        available=True,
        name="NVIDIA L4",
        vram_total_gb=22.5,
        vram_free_gb=22.0,
        compute_capability=(8, 9),
        supports_bf16=True,
        tier="l4_24gb",
    )
    env_l4 = _mock_env(l4)
    assert select_gpu_profile(env_l4, "sdxl").mixed_precision == "bf16"
    flux_l4 = select_gpu_profile(env_l4, "flux")
    assert flux_l4.recommended is True
    assert flux_l4.blocks_to_swap == 10

    a100 = GpuInfo(
        available=True,
        name="NVIDIA A100-SXM4-40GB",
        vram_total_gb=40.0,
        vram_free_gb=39.5,
        compute_capability=(8, 0),
        supports_bf16=True,
        tier="a100_40gb",
    )
    flux_a100 = select_gpu_profile(_mock_env(a100), "flux")
    assert flux_a100.blocks_to_swap == 0
    assert flux_a100.mixed_precision == "bf16"


def test_colab_setup_commands_preserve_pytorch() -> None:
    cmds = build_colab_setup_commands("/content/sd-scripts")
    joined = "\n".join(cmds)
    assert "kohya-ss/sd-scripts" in joined
    assert "pip install --quiet torch" not in joined
