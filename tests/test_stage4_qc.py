"""Tests for Stage 4: Multi-checkpoint QC comparison, contact sheet, and winner recommendation."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

from charlora.stage2_dataset import FaceObservation
from charlora.stage4_qc import build_qc_prompt_suite, evaluate_checkpoints


def _pattern_image(seed: int, blur: bool = False, over_sat: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    grad_x, grad_y = np.meshgrid(
        np.linspace(70, 180, 512, dtype=np.float32),
        np.linspace(80, 170, 512, dtype=np.float32),
    )
    base = np.stack(
        [
            np.clip(grad_x + rng.integers(-15, 15), 40, 210),
            np.clip(grad_y + rng.integers(-15, 15), 40, 210),
            np.clip((grad_x + grad_y) * 0.5, 40, 210),
        ],
        axis=-1,
    ).astype(np.uint8)
    if over_sat:
        base[:, :, 0] = 252
        base[:, :, 1] = 2
        base[:, :, 2] = 2
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(14):
        x0 = int(rng.integers(10, 380))
        y0 = int(rng.integers(10, 380))
        c = tuple(int(v) for v in rng.integers(50, 210, size=3))
        draw.rectangle([x0, y0, x0 + 95, y0 + 95], fill=c, outline=(25, 25, 25), width=3)
    if blur:
        arr_b = cv2.GaussianBlur(np.asarray(img), (45, 45), 18)
        img = Image.fromarray(arr_b)
    return img


class StubQcFaceAnalyzer:
    backend_name = "mock_arcface"

    def __init__(self, score_by_path_token: dict[str, float]) -> None:
        self.score_by_path_token = score_by_path_token

    def analyze(self, image_bgr: np.ndarray) -> FaceObservation:
        # Encode similarity using top-left red pixel intensity set by test fixture
        sim = float(image_bgr[0, 0, 2]) / 255.0
        vec = np.array([sim, np.sqrt(max(0.0, 1.0 - sim * sim)), 0.0, 0.0], dtype=np.float32)
        return FaceObservation(face_count=1, embedding=vec.tolist(), yaw=0.0, pitch=0.0, roll=0.0, backend=self.backend_name)


class StubClipScorer:
    backend_name = "mock_openclip"

    def score(self, image: Image.Image, text: str) -> float:
        # Encode prompt adherence in pixel (0, 1) green channel
        g = image.getpixel((1, 0))[1]
        return float(g) / 255.0


def test_stage4_selects_sweet_spot_checkpoint(tmp_path: Path) -> None:
    centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    centroid_p = tmp_path / "identity_centroid.npy"
    np.save(centroid_p, centroid)

    prompts = build_qc_prompt_suite("ohwx_linh", "woman")
    samples: dict[str, dict[str, str]] = {}

    # Checkpoint 200: UNDERFIT (low identity sim ~0.40, high clip ~0.80)
    # Checkpoint 1000: SWEET_SPOT (high identity sim ~0.85, high clip ~0.85, diverse sharp scenes)
    # Checkpoint 2200: OVERFIT_RIGID (high identity sim ~0.88, low clip ~0.35, identical scenes!)
    specs = [
        ("char_sdxl_lora-000200.safetensors", 0.40, 0.80, False, False),
        ("char_sdxl_lora-001000.safetensors", 0.85, 0.85, False, False),
        ("char_sdxl_lora-002200.safetensors", 0.88, 0.35, True, False),
    ]

    for ckpt_name, id_sim, clip_sim, identical_scenes, blur in specs:
        ckpt_dir = tmp_path / "qc_samples" / Path(ckpt_name).stem
        ckpt_dir.mkdir(parents=True)
        cat_map: dict[str, str] = {}
        for idx, spec in enumerate(prompts):
            seed = 777 if identical_scenes else (idx * 31 + 10)
            im = _pattern_image(seed=seed, blur=blur)
            im.putpixel((0, 0), (int(id_sim * 255), 0, 0))
            im.putpixel((1, 0), (0, int(clip_sim * 255), 0))
            img_p = ckpt_dir / f"{spec.category}.png"
            im.save(img_p)
            cat_map[spec.category] = str(img_p)
        samples[str(tmp_path / "checkpoints" / ckpt_name)] = cat_map

    report = evaluate_checkpoints(
        checkpoint_samples=samples,
        identity_centroid_path=centroid_p,
        character_name="Linh Studio",
        trigger_word="ohwx_linh",
        class_word="woman",
        workspace_dir=tmp_path,
        face_analyzer=StubQcFaceAnalyzer({}),
        clip_scorer=StubClipScorer(),
    )

    assert report.recommended_checkpoint_name == "char_sdxl_lora-001000.safetensors"
    by_name = {m.checkpoint_name: m for m in report.checkpoints}
    assert by_name["char_sdxl_lora-000200.safetensors"].diagnosis == "UNDERFIT"
    assert by_name["char_sdxl_lora-001000.safetensors"].diagnosis == "SWEET_SPOT"
    assert by_name["char_sdxl_lora-002200.safetensors"].diagnosis == "OVERFIT_RIGID"
    assert Path(report.contact_sheet_path).exists()
    assert (tmp_path / "reports" / "stage4_qc_report.md").exists()
