"""Tests for Stage 2: Read-only Dataset QC, Face Consistency, Dedup, Captioning & Staging."""

from pathlib import Path
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageDraw

from charlora.stage2_dataset import (
    FaceObservation,
    audit_and_stage_dataset,
    validate_trigger_word,
)


def _make_sharp_image(seed: int, size: tuple[int, int] = (1024, 1024)) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.integers(50, 200, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Distinct high-contrast shapes per seed so pHash & dHash differ cleanly
    for i in range(18):
        x0 = int(rng.integers(0, size[0] - 120))
        y0 = int(rng.integers(0, size[1] - 120))
        x1 = x0 + int(rng.integers(40, 180))
        y1 = y0 + int(rng.integers(40, 180))
        color = tuple(int(c) for c in rng.integers(10, 245, size=3))
        if (i + seed) % 2 == 0:
            draw.rectangle([x0, y0, x1, y1], fill=color, outline=(0, 0, 0), width=4)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color, outline=(255, 255, 255), width=4)
    return img


class DeterministicFaceAnalyzer:
    backend_name = "insightface_buffalo_l_mock"

    def __init__(self, outlier_marker_pixel: int = 250) -> None:
        self.call_idx = 0
        self.outlier_marker_pixel = outlier_marker_pixel
        self.base_vec = np.zeros(16, dtype=np.float32)
        self.base_vec[0] = 1.0

    def analyze(self, image_bgr: np.ndarray) -> FaceObservation:
        # Check top-left marker pixel to simulate an outlier person deterministically
        if int(image_bgr[0, 0, 2]) == self.outlier_marker_pixel and int(image_bgr[0, 0, 0]) == 0:
            vec = np.zeros(16, dtype=np.float32)
            vec[1] = 1.0  # Orthogonal -> cosine ~0.0
            return FaceObservation(face_count=1, embedding=vec.tolist(), yaw=0.0, pitch=0.0, roll=0.0, backend=self.backend_name)
        idx = self.call_idx
        self.call_idx += 1
        vec = self.base_vec.copy()
        vec[2] = 0.08 * ((idx % 3) - 1)
        vec = vec / np.linalg.norm(vec)
        yaws = [0.0, 25.0, -28.0, 52.0]
        return FaceObservation(
            face_count=1,
            embedding=vec.tolist(),
            yaw=yaws[idx % len(yaws)],
            pitch=2.0,
            roll=0.5,
            det_score=0.95,
            bbox_area_ratio=0.18,
            backend=self.backend_name,
        )


def test_trigger_word_validation() -> None:
    assert validate_trigger_word("ohwx_linh", "woman").valid is True
    assert validate_trigger_word("woman", "woman").valid is False
    assert validate_trigger_word("bad trigger!", "woman").valid is False
    assert validate_trigger_word("ab", "woman").valid is False


def test_stage2_read_only_audit_dedup_outlier_and_captioning(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_dataset"
    ws_dir = tmp_path / "workspace"
    raw_dir.mkdir()

    # 1. Create 14 distinct sharp 1024x1024 images with diverse sidecar captions
    captions = [
        "wearing a black blazer, smiling warmly, outdoor sunlight, close-up portrait",
        "wearing a red dress, neutral expression, soft studio light, medium shot",
        "wearing a denim jacket, laughing, golden hour light, standing full body",
        "wearing a white knit sweater, serious gaze, indoor window light, close-up",
    ]
    for i in range(14):
        im = _make_sharp_image(seed=100 + i, size=(1024, 1024))
        p = raw_dir / f"char_{i:02d}.png"
        im.save(p)
        p.with_suffix(".txt").write_text(captions[i % len(captions)], encoding="utf-8")

    # 2. Corrupt file
    (raw_dir / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg-stream")

    # 3. Low-resolution image (<512)
    _make_sharp_image(seed=501, size=(256, 256)).save(raw_dir / "tiny_256.png")

    # 4. Heavily blurred image
    sharp_arr = np.asarray(_make_sharp_image(seed=502, size=(1024, 1024)))
    blurred = cv2.GaussianBlur(sharp_arr, (61, 61), 25)
    Image.fromarray(blurred).save(raw_dir / "blurry.png")

    # 5. Exact duplicate of char_00.png
    (raw_dir / "dup_char_00.png").write_bytes((raw_dir / "char_00.png").read_bytes())

    # 6. Wrong-person outlier marked at pixel (0, 0) RGB=(250, 0, 0)
    outlier_im = _make_sharp_image(seed=999, size=(1024, 1024))
    outlier_im.putpixel((0, 0), (250, 0, 0))
    outlier_im.save(raw_dir / "wrong_person.png")

    # Snapshot hashes of raw_dir BEFORE audit to guarantee 100% read-only behavior
    before_snapshot = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(raw_dir.iterdir())
    }

    report = audit_and_stage_dataset(
        raw_dataset_dir=raw_dir,
        workspace_dir=ws_dir,
        character_name="Linh Studio",
        trigger_word="ohwx_linh",
        class_word="woman",
        face_analyzer=DeterministicFaceAnalyzer(),
        caption_backend="heuristic",
    )

    # Guarantee ZERO mutations to raw dataset
    after_snapshot = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(raw_dir.iterdir())
    }
    assert before_snapshot == after_snapshot

    assert report.total_files_scanned == 19
    assert report.approved_count == 14
    assert report.duplicate_count == 1
    assert report.rejected_count == 4  # corrupt, tiny, blurry, wrong_person
    assert report.readiness_grade in ("READY", "READY_WITH_WARNINGS")
    assert report.mean_face_similarity is not None and report.mean_face_similarity > 0.7

    staged_imgs = list((ws_dir / "dataset_staged").glob("*.png"))
    staged_txts = list((ws_dir / "dataset_staged").glob("*.txt"))
    assert len(staged_imgs) == 14
    assert len(staged_txts) == 14
    assert all(t.read_text(encoding="utf-8").startswith("ohwx_linh woman,") for t in staged_txts)
    assert (ws_dir / "identity_centroid.npy").exists()
    assert (ws_dir / "reports" / "stage2_dataset_quality.md").exists()
