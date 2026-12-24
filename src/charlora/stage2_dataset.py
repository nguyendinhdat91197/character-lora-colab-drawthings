"""Stage 2: Read-only Dataset QC, Face Consistency, Attribute Diversity, Local Auto-Captioning & Staging.

Operational guarantees:
- NEVER modifies, renames, or deletes any file in the original raw dataset directory.
- NEVER sends images to any external third-party API (100% local execution on Colab GPU/CPU).
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

COMMON_RESERVED_WORDS = {
    "woman",
    "man",
    "girl",
    "boy",
    "person",
    "people",
    "portrait",
    "photo",
    "image",
    "face",
    "character",
    "model",
    "actor",
    "actress",
    "human",
    "style",
    "realistic",
    "beautiful",
    "asian",
    "vietnamese",
    "young",
    "adult",
}

ATTRIBUTE_LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "expression": {
        "smiling": ("smile", "smiling", "grin", "happy", "cheerful", "joyful"),
        "laughing": ("laugh", "laughing", "giggle"),
        "neutral": ("neutral", "calm", "relaxed", "serene", "composed"),
        "serious": ("serious", "stern", "intense", "focused", "confident", "pensive"),
        "surprised": ("surprised", "shocked", "amazed", "astonished"),
        "sad": ("sad", "melancholy", "somber", "crying"),
    },
    "framing_pose": {
        "close_up": ("close-up", "closeup", "headshot", "face portrait", "tight shot"),
        "medium_shot": ("medium shot", "upper body", "waist up", "chest up", "bust shot"),
        "full_body": ("full body", "full-length", "standing full", "head to toe"),
        "sitting": ("sitting", "seated", "on a chair", "on a sofa", "on a bench"),
        "standing": ("standing", "walking", "leaning"),
        "action": ("running", "dancing", "jumping", "turning", "holding"),
    },
    "lighting": {
        "natural_daylight": ("daylight", "sunlight", "natural light", "outdoor", "bright sun"),
        "golden_hour": ("golden hour", "sunset", "warm light", "sunrise"),
        "studio": ("studio light", "softbox", "rim light", "studio portrait", "even lighting"),
        "indoor_ambient": ("indoor", "window light", "cafe", "office", "ambient light", "lamp"),
        "dramatic_low_key": ("dramatic", "neon", "night", "low-key", "shadow", "backlit", "cinematic"),
    },
    "outfit": {
        "casual_tshirt_hoodie": ("t-shirt", "tee", "hoodie", "sweatshirt", "jeans", "denim"),
        "formal_blazer_suit": ("suit", "blazer", "jacket", "coat", "shirt", "tie", "trench"),
        "dress_gown": ("dress", "gown", "skirt", "ao dai", "blouse"),
        "sportswear": ("sportswear", "athletic", "gym", "tracksuit", "tank top"),
        "knitwear_sweater": ("sweater", "cardigan", "knit", "turtleneck"),
    },
}


@dataclass
class FaceObservation:
    face_count: int = 0
    embedding: list[float] | None = None  # L2-normalized ArcFace 512-d vector
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    det_score: float | None = None
    bbox_area_ratio: float | None = None
    backend: str = "none"


class FaceAnalyzer(Protocol):
    backend_name: str

    def analyze(self, image_bgr: np.ndarray) -> FaceObservation:
        ...


class InsightFaceAnalyzer:
    """Local InsightFace (buffalo_l) ArcFace embedding + 3D head pose analyzer."""

    def __init__(self, use_gpu: bool = True, det_size: tuple[int, int] = (640, 640)) -> None:
        from insightface.app import FaceAnalysis  # type: ignore

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=det_size)
        self.backend_name = "insightface_buffalo_l"

    def analyze(self, image_bgr: np.ndarray) -> FaceObservation:
        faces = self.app.get(image_bgr)
        if not faces:
            return FaceObservation(face_count=0, backend=self.backend_name)
        h, w = image_bgr.shape[:2]
        img_area = max(float(h * w), 1.0)
        # Pick largest face as primary subject
        faces_sorted = sorted(
            faces,
            key=lambda f: max(0.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
            reverse=True,
        )
        primary = faces_sorted[0]
        emb = getattr(primary, "normed_embedding", None)
        if emb is None and getattr(primary, "embedding", None) is not None:
            raw = np.asarray(primary.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(raw))
            emb = raw / norm if norm > 0 else raw
        pose = getattr(primary, "pose", None)  # [pitch, yaw, roll] in InsightFace
        pitch = float(pose[0]) if pose is not None and len(pose) >= 3 else None
        yaw = float(pose[1]) if pose is not None and len(pose) >= 3 else None
        roll = float(pose[2]) if pose is not None and len(pose) >= 3 else None
        bbox = primary.bbox
        area_ratio = float(max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / img_area)
        return FaceObservation(
            face_count=len(faces),
            embedding=emb.astype(float).tolist() if emb is not None else None,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            det_score=float(getattr(primary, "det_score", 0.0)),
            bbox_area_ratio=round(area_ratio, 4),
            backend=self.backend_name,
        )


class OpenCVFallbackFaceAnalyzer:
    """Lightweight CPU fallback using OpenCV Haar cascade when InsightFace isn't installed."""

    def __init__(self) -> None:
        self.cascade = None
        try:
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            self.cascade = cv2.CascadeClassifier(cascade_path)
            self.backend_name = "opencv_haar_fallback"
        except Exception:
            self.backend_name = "noop_face_fallback"

    def analyze(self, image_bgr: np.ndarray) -> FaceObservation:
        if self.cascade is None:
            return FaceObservation(face_count=0, backend=self.backend_name)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        h, w = image_bgr.shape[:2]
        img_area = max(float(h * w), 1.0)
        if len(faces) == 0:
            return FaceObservation(face_count=0, backend=self.backend_name)
        largest = max(faces, key=lambda r: int(r[2]) * int(r[3]))
        area_ratio = float((largest[2] * largest[3]) / img_area)
        return FaceObservation(
            face_count=len(faces),
            embedding=None,
            yaw=None,
            pitch=None,
            roll=None,
            det_score=None,
            bbox_area_ratio=round(area_ratio, 4),
            backend=self.backend_name,
        )


def build_default_face_analyzer(use_gpu: bool = True) -> FaceAnalyzer:
    try:
        return InsightFaceAnalyzer(use_gpu=use_gpu)
    except Exception:
        return OpenCVFallbackFaceAnalyzer()


class LocalCaptioner(Protocol):
    backend_name: str

    def caption(self, image: Image.Image, image_path: Path) -> str:
        ...


class Florence2Captioner:
    """100% local Florence-2 VLM captioner running directly on Colab GPU (zero external API)."""

    def __init__(
        self,
        model_id: str = "microsoft/Florence-2-base",
        device: str | None = None,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoProcessor  # type: ignore

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=self.dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        self.backend_name = f"local_florence2:{model_id}"

    def caption(self, image: Image.Image, image_path: Path) -> str:
        import torch  # type: ignore

        task = "<MORE_DETAILED_CAPTION>"
        inputs = self.processor(text=task, images=image, return_tensors="pt").to(
            self.device, self.dtype
        )
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=160,
                num_beams=3,
                do_sample=False,
            )
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            text, task=task, image_size=(image.width, image.height)
        )
        return str(parsed.get(task, "")).strip()


class BlipLocalCaptioner:
    """100% local BLIP fallback captioner."""

    def __init__(
        self,
        model_id: str = "Salesforce/blip-image-captioning-large",
        device: str | None = None,
    ) -> None:
        import torch  # type: ignore
        from transformers import BlipForConditionalGeneration, BlipProcessor  # type: ignore

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()
        self.backend_name = f"local_blip:{model_id}"

    def caption(self, image: Image.Image, image_path: Path) -> str:
        import torch  # type: ignore

        inputs = self.processor(images=image, return_tensors="pt").to(self.device, self.dtype)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=80)
        return str(self.processor.decode(out[0], skip_special_tokens=True)).strip()


class HeuristicLocalCaptioner:
    """Deterministic offline captioner reading sidecar .txt or synthesizing structural photo traits."""

    backend_name = "local_heuristic_or_sidecar"

    def caption(self, image: Image.Image, image_path: Path) -> str:
        sidecar = image_path.with_suffix(".txt")
        if sidecar.exists():
            txt = sidecar.read_text(encoding="utf-8").strip()
            if txt:
                return txt
        w, h = image.size
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        mean_luma = float(arr.mean())
        framing = "portrait shot" if h > w * 1.15 else ("wide cinematic shot" if w > h * 1.15 else "medium shot")
        if mean_luma > 165:
            lighting = "bright natural daylight"
        elif mean_luma < 75:
            lighting = "dramatic low-key lighting"
        else:
            lighting = "soft studio light"
        return f"photorealistic {framing}, neutral expression, {lighting}, clean background"


def build_local_captioner(backend: str = "auto") -> LocalCaptioner:
    """Create a 100% local captioner (never calls any external API)."""
    mode = backend.lower().strip()
    if mode == "heuristic":
        return HeuristicLocalCaptioner()
    if mode in ("florence2", "auto"):
        try:
            return Florence2Captioner()
        except Exception:
            if mode == "florence2":
                raise
    if mode in ("blip", "auto"):
        try:
            return BlipLocalCaptioner()
        except Exception:
            if mode == "blip":
                raise
    return HeuristicLocalCaptioner()


@dataclass
class TriggerValidationResult:
    valid: bool
    normalized_trigger: str
    normalized_class: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_trigger_word(trigger_word: str, class_word: str = "woman") -> TriggerValidationResult:
    """Validate that trigger word is rare, clean, and won't collide with base concepts."""
    raw_trigger = trigger_word.strip()
    raw_class = class_word.strip().lower()
    errors: list[str] = []
    warnings: list[str] = []

    if not raw_trigger:
        errors.append("Trigger word không được để trống.")
    if len(raw_trigger) < 3:
        errors.append("Trigger word quá ngắn (< 3 ký tự), dễ trùng token phổ biến.")
    if len(raw_trigger) > 24:
        warnings.append("Trigger word dài (> 24 ký tự) có thể bị tách thành nhiều sub-token.")
    if not re.fullmatch(r"[A-Za-z0-9_]+", raw_trigger):
        errors.append("Trigger word chỉ nên gồm chữ không dấu, số và gạch dưới (ví dụ: ohwx_linh).")
    if raw_trigger.lower() in COMMON_RESERVED_WORDS:
        errors.append(
            f"Trigger word '{raw_trigger}' trùng từ phổ thông. Hãy dùng token hiếm như 'ohwx_{raw_trigger.lower()}' hoặc 'sks_{raw_trigger.lower()}'."
        )
    if "_" not in raw_trigger and raw_trigger.isalpha() and len(raw_trigger) <= 6:
        warnings.append(
            f"Hãy chắc chắn '{raw_trigger}' không phải tên người nổi tiếng hoặc từ tiếng Anh thông dụng."
        )
    if not raw_class or not re.fullmatch(r"[a-z ]+", raw_class):
        errors.append("Class word phải là danh từ tiếng Anh đơn giản (ví dụ: woman, man, person).")

    return TriggerValidationResult(
        valid=len(errors) == 0,
        normalized_trigger=raw_trigger,
        normalized_class=raw_class,
        warnings=warnings,
        errors=errors,
    )


def format_character_caption(raw_caption: str, trigger_word: str, class_word: str) -> str:
    """Format caption cleanly: '<trigger> <class>, <scene/outfit/expression/pose/lighting>'."""
    text = " ".join(raw_caption.replace("\n", " ").split()).strip(" ,.")
    prefix = f"{trigger_word} {class_word}"
    if not text:
        return f"photo of {prefix}"
    # Avoid duplicating trigger if sidecar already includes it
    if text.lower().startswith(trigger_word.lower()):
        return text
    # Strip generic opening phrases like "This image shows a woman..."
    cleaned = re.sub(
        r"^(the image shows|this image shows|a photo of|a photograph of|an image of|a close-up of)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return f"{prefix}, {cleaned}"


def classify_head_pose(yaw: float | None, pitch: float | None) -> str:
    if yaw is None:
        return "unknown"
    abs_yaw = abs(yaw)
    if abs_yaw <= 15.0:
        return "frontal"
    if abs_yaw <= 45.0:
        return "three_quarter_right" if yaw > 0 else "three_quarter_left"
    return "profile_right" if yaw > 0 else "profile_left"


def extract_caption_attributes(caption: str) -> dict[str, list[str]]:
    lower = caption.lower()
    found: dict[str, list[str]] = {}
    for category, mapping in ATTRIBUTE_LEXICON.items():
        matched = [
            label
            for label, keywords in mapping.items()
            if any(kw in lower for kw in keywords)
        ]
        found[category] = matched or ["unspecified"]
    return found


@dataclass
class ImageAuditRecord:
    filename: str
    source_path: str
    status: str  # approved | rejected | duplicate
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0
    aspect_ratio: float = 0.0
    blur_score: float = 0.0
    brightness_mean: float = 0.0
    clipped_ratio: float = 0.0
    phash: str | None = None
    dhash: str | None = None
    duplicate_of: str | None = None
    face_count: int = 0
    face_similarity: float | None = None
    face_angle: str = "unknown"
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    caption: str = ""
    attributes: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class DatasetAuditReport:
    raw_dataset_dir: str
    staged_dataset_dir: str
    character_name: str
    trigger_word: str
    class_word: str
    face_analyzer_backend: str
    captioner_backend: str
    total_files_scanned: int
    approved_count: int
    rejected_count: int
    duplicate_count: int
    mean_face_similarity: float | None
    min_face_similarity: float | None
    readiness_score: int  # 0-100
    readiness_grade: str  # READY | READY_WITH_WARNINGS | NEEDS_FIXES
    diversity_summary: dict[str, dict[str, int]]
    warnings: list[str]
    recommendations: list[str]
    records: list[ImageAuditRecord]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_image_metrics(image_rgb: Image.Image) -> tuple[float, float, float]:
    """Return (laplacian_blur_score, mean_brightness, clipped_pixel_ratio)."""
    arr_rgb = np.asarray(image_rgb, dtype=np.uint8)
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
    # Resize to consistent 512px short side so blur score is comparable across resolutions
    h, w = gray.shape[:2]
    scale = 512.0 / max(min(h, w), 1)
    if scale < 1.0:
        gray_norm = cv2.resize(
            gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        gray_norm = gray
    blur_score = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    brightness = float(gray.mean())
    clipped = float(((gray <= 4) | (gray >= 251)).mean())
    return round(blur_score, 2), round(brightness, 2), round(clipped, 4)


def audit_and_stage_dataset(
    *,
    raw_dataset_dir: str | Path,
    workspace_dir: str | Path,
    character_name: str,
    trigger_word: str,
    class_word: str = "woman",
    face_analyzer: FaceAnalyzer | None = None,
    captioner: LocalCaptioner | None = None,
    caption_backend: str = "auto",
    use_gpu_for_face: bool = True,
    min_resolution: int = 512,
    optimal_resolution: int = 1024,
    min_blur_score: float = 35.0,
    duplicate_hamming_threshold: int = 6,
    min_face_cosine_similarity: float = 0.45,
    on_progress: Callable[[str], None] | None = None,
) -> DatasetAuditReport:
    """Audit raw dataset in strict read-only mode, auto-caption locally, and stage clean copies."""
    raw_dir = Path(raw_dataset_dir)
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Thư mục dataset gốc không tồn tại: {raw_dir}")

    trig = validate_trigger_word(trigger_word, class_word)
    if not trig.valid:
        raise ValueError("Trigger/class word không hợp lệ: " + "; ".join(trig.errors))

    analyzer = face_analyzer or build_default_face_analyzer(use_gpu=use_gpu_for_face)
    cap_engine = captioner or build_local_captioner(backend=caption_backend)

    image_files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    if not image_files:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ ({SUPPORTED_IMAGE_EXTS}) trong {raw_dir}")

    records: list[ImageAuditRecord] = []
    loaded_images: dict[str, Image.Image] = {}
    embeddings: dict[str, np.ndarray] = {}
    hashes: list[tuple[str, imagehash.ImageHash, imagehash.ImageHash, int, float]] = []

    for idx, img_path in enumerate(image_files, start=1):
        if on_progress:
            on_progress(f"[{idx}/{len(image_files)}] Kiểm tra {img_path.name}")
        rec = ImageAuditRecord(
            filename=img_path.name,
            source_path=str(img_path),
            status="approved",
        )
        try:
            with Image.open(img_path) as im_raw:
                im_oriented = ImageOps.exif_transpose(im_raw)
                im_rgb = im_oriented.convert("RGB")
                im_rgb.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            rec.status = "rejected"
            rec.reasons.append(f"Ảnh lỗi/không đọc được: {exc}")
            records.append(rec)
            continue

        w, h = im_rgb.size
        rec.width = w
        rec.height = h
        rec.aspect_ratio = round(max(w, h) / max(min(w, h), 1), 3)
        min_side = min(w, h)

        if min_side < min_resolution:
            rec.status = "rejected"
            rec.reasons.append(f"Độ phân giải quá thấp ({w}x{h} < {min_resolution}px)")
        elif min_side < optimal_resolution:
            rec.warnings.append(
                f"Độ phân giải dưới mức tối ưu {optimal_resolution}px ({w}x{h}); có thể giảm chi tiết da/tóc."
            )
        if rec.aspect_ratio > 2.2:
            rec.warnings.append(f"Tỷ lệ khung hình quá dài/hẹp ({rec.aspect_ratio}:1).")

        blur_score, brightness, clipped = _compute_image_metrics(im_rgb)
        rec.blur_score = blur_score
        rec.brightness_mean = brightness
        rec.clipped_ratio = clipped

        if blur_score < min_blur_score:
            rec.status = "rejected"
            rec.reasons.append(f"Ảnh bị mờ/out-net (Laplacian variance={blur_score:.1f} < {min_blur_score})")
        if brightness < 25.0 or brightness > 235.0:
            rec.warnings.append(f"Ánh sáng cực đoan (độ sáng trung bình={brightness:.1f}/255).")
        if clipped > 0.35:
            rec.warnings.append(f"Tỷ lệ vùng cháy sáng/tối đen cao ({clipped*100:.1f}%).")

        ph = imagehash.phash(im_rgb)
        dh = imagehash.dhash(im_rgb)
        rec.phash = str(ph)
        rec.dhash = str(dh)

        if rec.status == "approved":
            hashes.append((img_path.name, ph, dh, w * h, blur_score))
            loaded_images[img_path.name] = im_rgb

            img_bgr = cv2.cvtColor(np.asarray(im_rgb), cv2.COLOR_RGB2BGR)
            obs = analyzer.analyze(img_bgr)
            rec.face_count = obs.face_count
            rec.yaw = obs.yaw
            rec.pitch = obs.pitch
            rec.roll = obs.roll
            rec.face_angle = classify_head_pose(obs.yaw, obs.pitch)

            if obs.face_count == 0 and analyzer.backend_name.startswith("insightface"):
                rec.warnings.append("Không phát hiện khuôn mặt rõ ràng (ảnh quay lưng hoặc bị che).")
            elif obs.face_count > 1:
                rec.warnings.append(
                    f"Phát hiện {obs.face_count} khuôn mặt — nên crop chỉ giữ nhân vật chính để tránh nhiễu danh tính."
                )
            if obs.embedding is not None:
                vec = np.asarray(obs.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    embeddings[img_path.name] = vec / norm

        records.append(rec)

    rec_by_name = {r.filename: r for r in records}

    # Near-duplicate detection (keep highest resolution, then sharpest)
    hashes_sorted = sorted(hashes, key=lambda x: (x[3], x[4]), reverse=True)
    kept_hashes: list[tuple[str, imagehash.ImageHash, imagehash.ImageHash]] = []
    for fname, ph, dh, _, _ in hashes_sorted:
        dup_match: str | None = None
        for k_name, k_ph, k_dh in kept_hashes:
            if (ph - k_ph) <= duplicate_hamming_threshold and (dh - k_dh) <= duplicate_hamming_threshold + 2:
                dup_match = k_name
                break
        if dup_match is not None:
            rec_by_name[fname].status = "duplicate"
            rec_by_name[fname].duplicate_of = dup_match
            rec_by_name[fname].reasons.append(f"Ảnh trùng lặp/gần giống với {dup_match}")
        else:
            kept_hashes.append((fname, ph, dh))

    # Character identity consistency via ArcFace centroid cosine similarity
    sims: list[float] = []
    active_embs = {
        fname: vec for fname, vec in embeddings.items() if rec_by_name[fname].status == "approved"
    }
    if len(active_embs) >= 2:
        centroid = np.mean(np.stack(list(active_embs.values()), axis=0), axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm
            for fname, vec in active_embs.items():
                cos_sim = float(np.clip(np.dot(vec, centroid), -1.0, 1.0))
                rec_by_name[fname].face_similarity = round(cos_sim, 4)
                sims.append(cos_sim)
                if cos_sim < min_face_cosine_similarity:
                    rec_by_name[fname].status = "rejected"
                    rec_by_name[fname].reasons.append(
                        f"Độ đồng nhất khuôn mặt quá thấp (ArcFace cosine={cos_sim:.3f} < {min_face_cosine_similarity}) — nghi ngờ khác nhân vật hoặc che mặt nặng."
                    )
                elif cos_sim < min_face_cosine_similarity + 0.12:
                    rec_by_name[fname].warnings.append(
                        f"Độ đồng nhất khuôn mặt trung bình thấp (cosine={cos_sim:.3f}) — kiểm tra lại góc mặt/ánh sáng."
                    )

    # Local auto-captioning & staging approved copies (NEVER modifies raw_dataset_dir)
    staged_dir = Path(workspace_dir) / "dataset_staged"
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)

    angle_counter: Counter[str] = Counter()
    attr_counters: dict[str, Counter[str]] = {k: Counter() for k in ATTRIBUTE_LEXICON}

    approved_records = [r for r in records if r.status == "approved"]
    for idx, rec in enumerate(approved_records, start=1):
        img = loaded_images[rec.filename]
        if on_progress:
            on_progress(f"[Caption {idx}/{len(approved_records)}] {rec.filename}")
        raw_cap = cap_engine.caption(img, Path(rec.source_path))
        final_cap = format_character_caption(raw_cap, trig.normalized_trigger, trig.normalized_class)
        rec.caption = final_cap
        rec.attributes = extract_caption_attributes(final_cap)

        angle_counter[rec.face_angle] += 1
        for cat, labels in rec.attributes.items():
            for label in labels:
                attr_counters[cat][label] += 1

        # Save clean copy in staged directory (original stays 100% untouched)
        stem = f"{idx:04d}_{Path(rec.filename).stem}"
        dst_img = staged_dir / f"{stem}.png"
        dst_txt = staged_dir / f"{stem}.txt"
        img.save(dst_img, format="PNG")
        dst_txt.write_text(final_cap + "\n", encoding="utf-8")

    # Save identity centroid for Stage 4 QC comparison
    if active_embs:
        valid_vecs = [
            vec for fname, vec in active_embs.items() if rec_by_name[fname].status == "approved"
        ]
        if valid_vecs:
            final_centroid = np.mean(np.stack(valid_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(final_centroid))
            if norm > 0:
                final_centroid = final_centroid / norm
            np.save(Path(workspace_dir) / "identity_centroid.npy", final_centroid)

    # Diversity & dataset readiness analysis
    warnings: list[str] = list(trig.warnings)
    recommendations: list[str] = []
    n_ok = len(approved_records)
    score = 100

    if n_ok < 10:
        score -= 35
        warnings.append(f"Số ảnh đạt chuẩn quá ít ({n_ok} ảnh). Khuyến nghị tối thiểu 15–30 ảnh đa dạng cho Character LoRA.")
        recommendations.append("Bổ sung thêm ảnh sắc nét ở nhiều góc mặt, biểu cảm và trang phục khác nhau.")
    elif n_ok < 15:
        score -= 15
        warnings.append(f"Dataset hơi nhỏ ({n_ok} ảnh). Dễ overfit nếu train quá nhiều steps.")
        recommendations.append("Nên bổ sung lên 18–30 ảnh hoặc dùng Rank=16, LR bảo thủ hơn.")
    elif n_ok > 80:
        warnings.append(f"Dataset khá lớn ({n_ok} ảnh): đảm bảo lọc kỹ ảnh trùng góc/trang phục để không loãng danh tính.")

    if not analyzer.backend_name.startswith("insightface"):
        warnings.append(
            f"Đang dùng bộ phân tích khuôn mặt dự phòng ({analyzer.backend_name}): "
            "chưa đo được ArcFace embedding & góc mặt 3D. Khi chạy trên Google Colab GPU, "
            "InsightFace buffalo_l sẽ tự động kích hoạt."
        )
        score -= 5

    if n_ok > 0:
        known_angles = {k: v for k, v in angle_counter.items() if k != "unknown"}
        if known_angles:
            frontal_ratio = known_angles.get("frontal", 0) / max(sum(known_angles.values()), 1)
            if frontal_ratio > 0.75:
                score -= 12
                warnings.append(
                    f"Tỷ lệ ảnh chính diện quá cao ({frontal_ratio*100:.0f}%). Thiếu góc 3/4 và góc nghiêng sẽ làm LoRA kém linh hoạt khi xoay góc máy."
                )
                recommendations.append("Bổ sung 25–35% ảnh góc 3/4 trái/phải và 10–15% góc nghiêng.")

        outfit_counts = {k: v for k, v in attr_counters["outfit"].items() if k != "unspecified"}
        if outfit_counts:
            top_outfit, top_n = max(outfit_counts.items(), key=lambda kv: kv[1])
            if top_n / n_ok > 0.65 and len(outfit_counts) <= 2:
                score -= 10
                warnings.append(
                    f"Trang phục bị lặp cao ('{top_outfit}' chiếm {top_n}/{n_ok} ảnh) -> nguy cơ khóa cứng trang phục (outfit bleed)."
                )
                recommendations.append("Bổ sung thêm ảnh với ít nhất 4–5 bộ trang phục khác nhau và mô tả kỹ trang phục trong caption.")

        light_counts = {k: v for k, v in attr_counters["lighting"].items() if k != "unspecified"}
        if len(light_counts) <= 1 and n_ok >= 8:
            score -= 8
            warnings.append("Ánh sáng ít đa dạng -> LoRA có thể bị dính tone màu/ánh sáng cố định.")
            recommendations.append("Thêm ảnh ánh sáng tự nhiên ngoài trời, trong nhà và ánh sáng cinematic/studio.")

        expr_counts = {k: v for k, v in attr_counters["expression"].items() if k != "unspecified"}
        if len(expr_counts) <= 1 and n_ok >= 8:
            score -= 8
            warnings.append("Biểu cảm ít đa dạng -> nhân vật dễ bị 'đơ mặt' khi prompt đổi biểu cảm.")
            recommendations.append("Bổ sung ảnh cười nhẹ, nghiêm túc, tự nhiên và nhìn lệch ống kính.")

        low_res_count = sum(1 for r in approved_records if min(r.width, r.height) < optimal_resolution)
        if low_res_count / n_ok > 0.4:
            score -= 8
            warnings.append(
                f"{low_res_count}/{n_ok} ảnh có cạnh nhỏ hơn {optimal_resolution}px — có thể làm giảm độ chân thực kết cấu da ở SDXL/FLUX."
            )

    if sims:
        mean_sim = round(float(np.mean(sims)), 4)
        min_sim = round(float(np.min(sims)), 4)
        if mean_sim < 0.60:
            score -= 15
            warnings.append(f"Độ đồng nhất khuôn mặt trung bình thấp (ArcFace={mean_sim:.3f}). Kiểm tra ảnh bị lệch danh tính.")
    else:
        mean_sim = None
        min_sim = None

    score = max(0, min(100, score))
    if score >= 80 and n_ok >= 12:
        grade = "READY"
    elif score >= 60 and n_ok >= 8:
        grade = "READY_WITH_WARNINGS"
    else:
        grade = "NEEDS_FIXES"

    diversity_summary = {
        "face_angle": dict(angle_counter),
        **{cat: dict(cnt) for cat, cnt in attr_counters.items()},
    }

    report = DatasetAuditReport(
        raw_dataset_dir=str(raw_dir),
        staged_dataset_dir=str(staged_dir),
        character_name=character_name,
        trigger_word=trig.normalized_trigger,
        class_word=trig.normalized_class,
        face_analyzer_backend=analyzer.backend_name,
        captioner_backend=cap_engine.backend_name,
        total_files_scanned=len(records),
        approved_count=n_ok,
        rejected_count=sum(1 for r in records if r.status == "rejected"),
        duplicate_count=sum(1 for r in records if r.status == "duplicate"),
        mean_face_similarity=mean_sim,
        min_face_similarity=min_sim,
        readiness_score=score,
        readiness_grade=grade,
        diversity_summary=diversity_summary,
        warnings=warnings,
        recommendations=recommendations,
        records=records,
    )
    save_dataset_report(workspace_dir, report)
    return report


def render_dataset_report_markdown(report: DatasetAuditReport) -> str:
    lines = [
        f"# Báo cáo Chất lượng Dataset — Nhân vật `{report.character_name}`",
        "",
        "## 1. Tổng quan kiểm định (Dataset gốc giữ nguyên 100% chỉ đọc)",
        "| Chỉ số | Kết quả |",
        "|---|---|",
        f"| Thư mục gốc (chỉ đọc) | `{report.raw_dataset_dir}` |",
        f"| Thư mục staging đã lọc + caption | `{report.staged_dataset_dir}` |",
        f"| Trigger word / Class word | `{report.trigger_word}` / `{report.class_word}` |",
        f"| Tổng số ảnh quét | `{report.total_files_scanned}` |",
        f"| Ảnh đạt chuẩn (Approved) | `{report.approved_count}` |",
        f"| Ảnh trùng lặp (Duplicate) | `{report.duplicate_count}` |",
        f"| Ảnh bị loại (Rejected) | `{report.rejected_count}` |",
        f"| Độ đồng nhất khuôn mặt TB (ArcFace) | `{report.mean_face_similarity if report.mean_face_similarity is not None else 'N/A'}` |",
        f"| Backend khuôn mặt / Caption | `{report.face_analyzer_backend}` / `{report.captioner_backend}` |",
        f"| **Điểm sẵn sàng huấn luyện** | **`{report.readiness_score}/100` (`{report.readiness_grade}`)** |",
        "",
        "## 2. Phân tích đa dạng (Góc mặt, Biểu cảm, Tư thế, Ánh sáng, Trang phục)",
    ]
    for category, counts in report.diversity_summary.items():
        summary_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
        lines.append(f"- **{category}**: {summary_str or 'Không có dữ liệu'}")

    if report.warnings:
        lines += ["", "## 3. Cảnh báo chất lượng"]
        for w in report.warnings:
            lines.append(f"- ⚠️ {w}")

    if report.recommendations:
        lines += ["", "## 4. Đề xuất cải thiện trước khi huấn luyện"]
        for rec in report.recommendations:
            lines.append(f"- ✅ {rec}")

    flagged = [r for r in report.records if r.status != "approved" or r.warnings]
    if flagged:
        lines += [
            "",
            "## 5. Chi tiết ảnh bị loại / trùng lặp / có cảnh báo",
            "| File | Trạng thái | Kích thước | Blur | Face Sim | Ghi chú |",
            "|---|---|---|---|---|---|",
        ]
        for r in flagged[:50]:
            notes = "; ".join(r.reasons + r.warnings)
            sim_s = f"{r.face_similarity:.3f}" if r.face_similarity is not None else "N/A"
            lines.append(
                f"| `{r.filename}` | `{r.status}` | `{r.width}x{r.height}` | `{r.blur_score:.1f}` | `{sim_s}` | {notes} |"
            )

    return "\n".join(lines) + "\n"


def save_dataset_report(workspace_dir: str | Path, report: DatasetAuditReport) -> tuple[Path, Path]:
    out_dir = Path(workspace_dir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage2_dataset_quality.json"
    md_path = out_dir / "stage2_dataset_quality.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_dataset_report_markdown(report), encoding="utf-8")
    return json_path, md_path
