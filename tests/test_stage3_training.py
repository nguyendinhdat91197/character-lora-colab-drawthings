"""Tests for Stage 3: Training recommender, confirmation gate, resume, CLI builder, and overfit detection."""

from pathlib import Path
import pytest

from charlora.stage1_env import EnvironmentReport, GpuInfo, select_gpu_profile
from charlora.stage3_training import (
    analyze_training_health,
    assert_training_confirmed,
    build_sd_scripts_command,
    confirm_training_config,
    find_latest_resume_state,
    parse_training_log_line,
    recommend_training_config,
    run_training,
    save_proposed_training_config,
)
from charlora.state import StateManager


def _t4_profile(arch: str = "sdxl"):
    env = EnvironmentReport(
        is_colab=True,
        os_info="Linux",
        python_version="3.12",
        pytorch_version="2.5",
        pytorch_cuda_version="12.4",
        cpu_count=2,
        ram_total_gb=12.7,
        ram_available_gb=11.0,
        disk_local_total_gb=100.0,
        disk_local_free_gb=60.0,
        drive_mounted=True,
        disk_drive_free_gb=50.0,
        gpu=GpuInfo(
            available=True,
            name="Tesla T4",
            vram_total_gb=15.0,
            vram_free_gb=14.5,
            compute_capability=(7, 5),
            supports_bf16=False,
            tier="t4_15gb",
        ),
    )
    return select_gpu_profile(env, arch)


def test_confirmation_gate_blocks_unapproved_and_mutated_config(tmp_path: Path) -> None:
    mgr = StateManager(tmp_path)
    state = mgr.load_or_create(
        run_id="test_run",
        character_name="Linh",
        trigger_word="ohwx_linh",
        class_word="woman",
        architecture="sdxl",
    )
    cfg = recommend_training_config(
        character_name="Linh",
        trigger_word="ohwx_linh",
        class_word="woman",
        approved_image_count=24,
        dataset_readiness_score=88,
        gpu_profile=_t4_profile("sdxl"),
        workspace_dir=tmp_path,
    )
    _, toml_p, _ = save_proposed_training_config(cfg, tmp_path)

    # Must block before confirmation
    with pytest.raises(PermissionError):
        run_training(state_mgr=mgr, state=state, config=cfg, dataset_toml_path=toml_p, dry_run=True)

    # Must block when user_confirmed=False
    with pytest.raises(PermissionError):
        confirm_training_config(mgr, state, cfg, user_confirmed=False)

    # Confirming unlocks dry-run command generation
    approved_hash = confirm_training_config(mgr, state, cfg, user_confirmed=True)
    assert state.approved_config_hash == approved_hash
    toml_txt = toml_p.read_text(encoding="utf-8")
    assert "shuffle_caption = false" in toml_txt
    res = run_training(state_mgr=mgr, state=state, config=cfg, dataset_toml_path=toml_p, dry_run=True)
    assert res["dry_run"] is True
    assert any("sdxl_train_network.py" in tok for tok in res["command"])
    assert "--full_fp16" in res["command"]
    assert "--lowram" in res["command"]
    assert "--no_half_vae" not in res["command"]
    assert "--vae_batch_size" in res["command"]
    assert "--save_state" in res["command"]

    # Mutating config after approval must re-trigger block!
    cfg.learning_rate = 5e-4
    with pytest.raises(PermissionError):
        assert_training_confirmed(state, cfg)


def test_flux_command_and_resume_detection(tmp_path: Path) -> None:
    cfg = recommend_training_config(
        character_name="Minh",
        trigger_word="sks_minh",
        class_word="man",
        approved_image_count=20,
        dataset_readiness_score=85,
        gpu_profile=_t4_profile("flux"),
        workspace_dir=tmp_path,
        clip_l_path="/models/clip_l.safetensors",
        t5xxl_path="/models/t5xxl_fp8.safetensors",
        vae_path="/models/ae.safetensors",
    )
    _, toml_p, _ = save_proposed_training_config(cfg, tmp_path)
    out_dir = Path(cfg.output_dir)
    (out_dir / "minh_flux_lora-step000250-state").mkdir(parents=True)
    (out_dir / "minh_flux_lora-step000750-state").mkdir(parents=True)

    latest = find_latest_resume_state(out_dir)
    assert latest is not None and latest.name.endswith("000750-state")

    cfg.resume_from_state = str(latest)
    cmd = build_sd_scripts_command(cfg, dataset_toml_path=toml_p)
    assert any("flux_train_network.py" in tok for tok in cmd)
    assert "--fp8_base" in cmd
    assert "--blocks_to_swap" in cmd
    assert "--resume" in cmd


def test_log_parser_and_overfit_underfit_detector(tmp_path: Path) -> None:
    assert parse_training_log_line("steps:  45%|████ | 450/1000 [08:12<10:01, avr_loss=0.0842]") == (450, 0.0842)

    healthy_pts = [{"step": s, "loss": 0.14 - 0.045 * (s / 1000)} for s in range(50, 1050, 50)]
    plot_p = tmp_path / "loss.png"
    diag_ok = analyze_training_health(healthy_pts, approved_image_count=20, effective_batch_size=2, plot_output_path=plot_p)
    assert diag_ok.status == "HEALTHY_CONVERGENCE"
    assert plot_p.exists()

    underfit_pts = [{"step": s, "loss": 0.140 - 0.002 * (s / 250)} for s in range(25, 275, 25)]
    diag_under = analyze_training_health(underfit_pts, approved_image_count=20, effective_batch_size=2)
    assert diag_under.status == "UNDERFITTING_RISK"

    overfit_pts = [{"step": s, "loss": 0.16 - 0.11 * (s / 2400)} for s in range(100, 2500, 100)]
    diag_over = analyze_training_health(overfit_pts, approved_image_count=20, effective_batch_size=2)
    assert diag_over.status == "OVERFITTING_RISK"

    nan_pts = [{"step": s, "loss": float("nan") if s == 400 else 0.11} for s in range(100, 700, 100)]
    diag_nan = analyze_training_health(nan_pts, approved_image_count=20, effective_batch_size=2)
    assert diag_nan.status == "INSTABILITY_NAN_SPIKE"
