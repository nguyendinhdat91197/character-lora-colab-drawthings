"""Unit tests for Kaggle 2xT4 Hybrid SDXL + LoRA -> FLUX.1-schnell Batch Pipeline."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import nbformat
from PIL import Image

from charlora.kaggle_batch import (
    BatchJob,
    build_comparison_outputs,
    is_valid_image,
    load_batch_jobs,
    parse_aspect_size,
    shard_jobs_round_robin,
    strip_trigger_for_flux,
)


def test_parse_aspect_size_and_alignment() -> None:
    assert parse_aspect_size("896x1152") == (896, 1152)
    assert parse_aspect_size("1344x768") == (1344, 768)
    # Non-multiple of 16 rounds down to multiple of 16
    assert parse_aspect_size("1000x750") == (992, 736)
    assert parse_aspect_size(None) == (896, 1152)


def test_strip_trigger_for_flux() -> None:
    prompt = "raw photorealistic studio headshot of ohwx young Asian woman, natural skin"
    cleaned = strip_trigger_for_flux(prompt, "ohwx")
    assert "ohwx" not in cleaned.lower()
    assert "raw photorealistic studio headshot of young Asian woman, natural skin" == cleaned


def test_load_batch_jobs_json_csv_txt(tmp_path: Path) -> None:
    json_path = tmp_path / "prompts.json"
    json_path.write_text(
        json.dumps(
            [
                {"id": "01_studio", "prompt": "photo of ohwx woman", "aspect": "896x1152"},
                {"id": "02_cafe", "prompt": "candid ohwx woman in cafe", "aspect": "1344x768"},
            ]
        ),
        encoding="utf-8",
    )
    jobs = load_batch_jobs(json_path, trigger_word="ohwx", seeds_per_prompt=2, base_seed=1000)
    assert len(jobs) == 4
    assert jobs[0].job_id == "01_studio_s1000"
    assert jobs[1].job_id == "01_studio_s1001"
    assert jobs[2].width == 1344 and jobs[2].height == 768
    assert jobs[0].flux_prompt == "photo of woman"

    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text("id,prompt,aspect\nscene_a,portrait of ohwx woman,1024x1024\n", encoding="utf-8")
    csv_jobs = load_batch_jobs(csv_path, trigger_word="ohwx", seeds_per_prompt=1)
    assert len(csv_jobs) == 1
    assert csv_jobs[0].width == 1024

    txt_path = tmp_path / "prompts.txt"
    txt_path.write_text("# comment\nportrait of ohwx woman\n", encoding="utf-8")
    txt_jobs = load_batch_jobs(txt_path, trigger_word="ohwx", seeds_per_prompt=1)
    assert len(txt_jobs) == 1


def test_shard_jobs_round_robin() -> None:
    jobs = [
        BatchJob(
            job_id=f"j{i}",
            prompt_id=f"p{i}",
            seed=i,
            prompt="a",
            flux_prompt="a",
            negative_prompt="b",
            width=896,
            height=1152,
        )
        for i in range(5)
    ]
    shards = shard_jobs_round_robin(jobs, 2)
    assert len(shards) == 2
    assert [j.job_id for j in shards[0]] == ["j0", "j2", "j4"]
    assert [j.job_id for j in shards[1]] == ["j1", "j3"]


def test_is_valid_image() -> None:
    black = Image.new("RGB", (64, 64), (0, 0, 0))
    assert is_valid_image(black) is False

    varied = Image.new("RGB", (64, 64), (100, 120, 140))
    for x in range(32):
        for y in range(64):
            varied.putpixel((x, y), (220, 180, 160))
    assert is_valid_image(varied) is True


def test_build_comparison_outputs(tmp_path: Path) -> None:
    p1_dir = tmp_path / "pass1_sdxl"
    p2_dir = tmp_path / "pass2_flux"
    p1_dir.mkdir()
    p2_dir.mkdir()

    job = BatchJob(
        job_id="01_studio_s1000",
        prompt_id="01_studio",
        seed=1000,
        prompt="ohwx woman",
        flux_prompt="woman",
        negative_prompt="blurry",
        width=256,
        height=256,
    )
    Image.new("RGB", (256, 256), (90, 110, 130)).save(p1_dir / f"{job.job_id}.png")
    Image.new("RGB", (256, 256), (110, 140, 160)).save(p2_dir / f"{job.job_id}.png")

    artifacts = build_comparison_outputs([job], tmp_path, [job.to_dict()])
    assert Path(artifacts["contact_sheet"]).exists()
    assert Path(artifacts["manifest"]).exists()
    assert Path(artifacts["zip_archive"]).exists()

    with zipfile.ZipFile(artifacts["zip_archive"], "r") as zf:
        names = set(zf.namelist())
        assert "pass1_sdxl/01_studio_s1000.png" in names
        assert "pass2_flux/01_studio_s1000.png" in names
        assert "compare_pairs/01_studio_s1000_compare.jpg" in names
        assert "contact_sheet_compare.jpg" in names
        assert "manifest.json" in names


def test_kaggle_notebook_exists_and_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "Kaggle_2xT4_SDXL_FLUX_Batch.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 4
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 3
