"""Tests for Stage 5: Safetensors validation, Draw Things compatibility, and full E2E pipeline."""

from pathlib import Path
import json
import nbformat
import numpy as np
from safetensors.numpy import save_file

from charlora.cli import main as cli_main
from charlora.stage5_export import export_final_bundle, inspect_safetensors_lora


def _write_mock_sdxl_lora(path: Path, *, rank: int = 32, zero_up: bool = False, inject_nan: bool = False) -> Path:
    rng = np.random.default_rng(42)
    up = np.zeros((64, rank), dtype=np.float16) if zero_up else rng.normal(0, 0.02, size=(64, rank)).astype(np.float16)
    down = rng.normal(0, 0.02, size=(rank, 64)).astype(np.float16)
    if inject_nan:
        up[0, 0] = np.nan
    tensors = {
        "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight": down,
        "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight": up,
        "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.alpha": np.array(16.0, dtype=np.float16),
    }
    save_file(
        tensors,
        str(path),
        metadata={"ss_network_dim": str(rank), "ss_network_alpha": "16", "ss_base_model_version": "sdxl_base_v1-0"},
    )
    return path


def _write_mock_flux_lora(path: Path, *, rank: int = 16) -> Path:
    rng = np.random.default_rng(7)
    tensors = {
        "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": rng.normal(0, 0.02, size=(rank, 64)).astype(np.float16),
        "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight": rng.normal(0, 0.02, size=(64, rank)).astype(np.float16),
        "lora_unet_single_blocks_0_linear1.lora_down.weight": rng.normal(0, 0.02, size=(rank, 64)).astype(np.float16),
        "lora_unet_single_blocks_0_linear1.lora_up.weight": rng.normal(0, 0.02, size=(64, rank)).astype(np.float16),
    }
    save_file(tensors, str(path), metadata={"ss_network_dim": str(rank), "ss_network_alpha": "16"})
    return path


def test_safetensors_validator_sdxl_flux_and_failure_modes(tmp_path: Path) -> None:
    good_sdxl = _write_mock_sdxl_lora(tmp_path / "good_sdxl.safetensors", rank=32)
    insp = inspect_safetensors_lora(good_sdxl, expected_architecture="sdxl")
    assert insp.compatible_with_draw_things is True
    assert insp.detected_format == "kohya_sdxl"
    assert insp.inferred_ranks == [32]
    assert insp.nan_tensor_count == 0

    good_flux = _write_mock_flux_lora(tmp_path / "good_flux.safetensors", rank=16)
    insp_f = inspect_safetensors_lora(good_flux, expected_architecture="flux")
    assert insp_f.compatible_with_draw_things is True
    assert insp_f.detected_format == "kohya_flux"
    assert insp_f.inferred_ranks == [16]

    # Dead zero-weight LoRA must fail compatibility
    dead_lora = _write_mock_sdxl_lora(tmp_path / "dead.safetensors", zero_up=True)
    insp_dead = inspect_safetensors_lora(dead_lora, expected_architecture="sdxl")
    assert insp_dead.compatible_with_draw_things is False
    assert any("dead LoRA" in msg for msg in insp_dead.compatibility_issues)

    # NaN LoRA must fail compatibility
    nan_lora = _write_mock_sdxl_lora(tmp_path / "nan.safetensors", inject_nan=True)
    insp_nan = inspect_safetensors_lora(nan_lora, expected_architecture="sdxl")
    assert insp_nan.compatible_with_draw_things is False
    assert insp_nan.nan_tensor_count == 1

    # Architecture mismatch must fail
    mismatch = inspect_safetensors_lora(good_sdxl, expected_architecture="flux")
    assert mismatch.compatible_with_draw_things is False


def test_export_final_bundle_and_cli_smoke(tmp_path: Path) -> None:
    ckpt = _write_mock_sdxl_lora(tmp_path / "linh_sdxl_lora-001000.safetensors", rank=32)
    ws = tmp_path / "run_ws"
    bundle = export_final_bundle(
        best_checkpoint_path=ckpt,
        workspace_dir=ws,
        character_name="Linh Studio",
        trigger_word="ohwx_linh",
        class_word="woman",
        architecture="sdxl",
        base_model_path="stabilityai/stable-diffusion-xl-base-1.0",
        recommended_lora_strength=0.85,
        stage1_summary={"gpu_tier": "t4_15gb"},
        stage2_summary={"approved_count": 20, "readiness_score": 90},
        stage3_summary={"last_step": 1600},
        stage4_summary={"recommended_checkpoint": ckpt.name},
    )
    assert bundle["compatible_with_draw_things"] is True
    for key in (
        "exported_lora_path",
        "metadata_path",
        "prompts_json_path",
        "prompts_md_path",
        "draw_things_guide_path",
        "training_report_path",
    ):
        assert Path(bundle[key]).exists()

    meta = json.loads(Path(bundle["metadata_path"]).read_text(encoding="utf-8"))
    assert meta["trigger_word"] == "ohwx_linh"
    assert meta["recommended_lora_strength"] == 0.85

    # CLI validate returns 0 for valid LoRA
    assert cli_main(["stage5-validate", "--lora", bundle["exported_lora_path"], "--architecture", "sdxl"]) == 0


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "Character_LoRA_Colab_Pipeline.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "CONFIRM_TRAINING = False" in full_src
    assert "drive.mount" in full_src
    assert "export_final_bundle" in full_src
