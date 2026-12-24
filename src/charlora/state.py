"""Crash-safe persistent state management for resumable Google Colab runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_dict_hash(data: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a JSON-serializable dictionary."""
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class StageRecord:
    status: str = "pending"  # pending | in_progress | completed | failed
    started_at: str | None = None
    completed_at: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class RunState:
    run_id: str
    character_name: str
    trigger_word: str
    class_word: str
    architecture: str = "sdxl"
    workspace_dir: str = ""
    raw_dataset_dir: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    approved_config_hash: str | None = None
    approved_at: str | None = None
    latest_resume_state_dir: str | None = None
    best_checkpoint_path: str | None = None
    exported_lora_path: str | None = None
    stages: dict[str, StageRecord] = field(
        default_factory=lambda: {
            "stage1_env": StageRecord(),
            "stage2_dataset": StageRecord(),
            "stage3_training": StageRecord(),
            "stage4_qc": StageRecord(),
            "stage5_export": StageRecord(),
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunState":
        stages_raw = data.get("stages", {})
        stages = {
            name: StageRecord(**val) if isinstance(val, dict) else val
            for name, val in stages_raw.items()
        }
        for key in (
            "stage1_env",
            "stage2_dataset",
            "stage3_training",
            "stage4_qc",
            "stage5_export",
        ):
            stages.setdefault(key, StageRecord())
        filtered = {k: v for k, v in data.items() if k != "stages"}
        return cls(**filtered, stages=stages)


class StateManager:
    """Atomic JSON persistence on Google Drive or local disk so Colab disconnects never lose state."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.workspace_dir / "run_state.json"

    def exists(self) -> bool:
        return self.state_path.exists()

    def load(self) -> RunState:
        if not self.state_path.exists():
            raise FileNotFoundError(f"Run state file not found: {self.state_path}")
        with self.state_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return RunState.from_dict(data)

    def load_or_create(
        self,
        *,
        run_id: str,
        character_name: str,
        trigger_word: str,
        class_word: str,
        architecture: str = "sdxl",
        raw_dataset_dir: str = "",
    ) -> RunState:
        if self.exists():
            state = self.load()
            state.workspace_dir = str(self.workspace_dir)
            if raw_dataset_dir:
                state.raw_dataset_dir = str(raw_dataset_dir)
            self.save(state)
            return state
        state = RunState(
            run_id=run_id,
            character_name=character_name,
            trigger_word=trigger_word,
            class_word=class_word,
            architecture=architecture,
            workspace_dir=str(self.workspace_dir),
            raw_dataset_dir=str(raw_dataset_dir),
        )
        self.save(state)
        return state

    def save(self, state: RunState) -> Path:
        state.updated_at = utc_now_iso()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".run_state_", suffix=".tmp", dir=str(self.workspace_dir)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state.to_dict(), fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.state_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return self.state_path

    def mark_stage_started(self, state: RunState, stage_key: str) -> RunState:
        rec = state.stages.setdefault(stage_key, StageRecord())
        rec.status = "in_progress"
        rec.started_at = utc_now_iso()
        rec.error = None
        self.save(state)
        return state

    def mark_stage_completed(
        self, state: RunState, stage_key: str, summary: dict[str, Any] | None = None
    ) -> RunState:
        rec = state.stages.setdefault(stage_key, StageRecord())
        rec.status = "completed"
        rec.completed_at = utc_now_iso()
        rec.error = None
        if summary is not None:
            rec.summary = summary
        self.save(state)
        return state

    def mark_stage_failed(self, state: RunState, stage_key: str, error: str) -> RunState:
        rec = state.stages.setdefault(stage_key, StageRecord())
        rec.status = "failed"
        rec.error = error
        self.save(state)
        return state

    def record_config_approval(self, state: RunState, config_dict: dict[str, Any]) -> str:
        cfg_hash = stable_dict_hash(config_dict)
        state.approved_config_hash = cfg_hash
        state.approved_at = utc_now_iso()
        self.save(state)
        return cfg_hash
