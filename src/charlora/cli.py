"""Command-line interface for running Character LoRA pipeline stages cleanly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from charlora.stage1_env import (
    inspect_environment,
    save_environment_report,
    select_gpu_profile,
)
from charlora.stage2_dataset import audit_and_stage_dataset
from charlora.stage3_training import (
    TrainingConfig,
    analyze_training_health,
    confirm_training_config,
    load_metrics_jsonl,
    recommend_training_config,
    run_training,
    save_proposed_training_config,
)
from charlora.stage5_export import export_final_bundle, inspect_safetensors_lora
from charlora.state import StateManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="charlora",
        description="Character LoRA Training Pipeline for Google Colab -> Draw Things (Mac mini 32GB).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("stage1", help="Inspect hardware/GPU/CUDA/RAM/Disk and generate optimization profiles")
    p1.add_argument("--workspace", required=True)
    p1.add_argument("--drive-path", default="/content/drive/MyDrive")

    p2 = sub.add_parser("stage2", help="Audit raw dataset (read-only), auto-caption locally, and stage approved copies")
    p2.add_argument("--raw-dataset", required=True)
    p2.add_argument("--workspace", required=True)
    p2.add_argument("--character-name", required=True)
    p2.add_argument("--trigger-word", required=True)
    p2.add_argument("--class-word", default="woman")
    p2.add_argument("--caption-backend", default="auto", choices=["auto", "florence2", "blip", "heuristic"])

    p3 = sub.add_parser("stage3-plan", help="Generate recommended training config & Kohya TOML (does NOT start training)")
    p3.add_argument("--workspace", required=True)
    p3.add_argument("--architecture", default="sdxl", choices=["sdxl", "flux"])
    p3.add_argument("--base-model", default=None)

    p3c = sub.add_parser("stage3-confirm", help="Confirm proposed training config hash before training")
    p3c.add_argument("--workspace", required=True)
    p3c.add_argument("--architecture", default="sdxl", choices=["sdxl", "flux"])
    p3c.add_argument("--yes", action="store_true", help="Explicit user approval flag")

    p3r = sub.add_parser("stage3-train", help="Run confirmed training with auto-resume & telemetry")
    p3r.add_argument("--workspace", required=True)
    p3r.add_argument("--architecture", default="sdxl", choices=["sdxl", "flux"])
    p3r.add_argument("--sd-scripts-dir", default="/content/sd-scripts")
    p3r.add_argument("--dry-run", action="store_true")

    p5v = sub.add_parser("stage5-validate", help="Inspect a .safetensors LoRA for Draw Things compatibility")
    p5v.add_argument("--lora", required=True)
    p5v.add_argument("--architecture", default="sdxl", choices=["sdxl", "flux"])

    p5e = sub.add_parser("stage5-export", help="Export final LoRA bundle, Draw Things guide, prompts & report")
    p5e.add_argument("--workspace", required=True)
    p5e.add_argument("--checkpoint", required=True)
    p5e.add_argument("--architecture", default="sdxl", choices=["sdxl", "flux"])
    p5e.add_argument("--base-model", required=True)
    p5e.add_argument("--character-name", required=True)
    p5e.add_argument("--trigger-word", required=True)
    p5e.add_argument("--class-word", default="woman")
    p5e.add_argument("--strength", type=float, default=0.85)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stage1":
        env = inspect_environment(local_work_path=args.workspace, drive_path=args.drive_path)
        sdxl_prof = select_gpu_profile(env, "sdxl")
        flux_prof = select_gpu_profile(env, "flux")
        json_p, md_p = save_environment_report(args.workspace, env, sdxl_prof, flux_prof)
        print(json.dumps({"json_report": str(json_p), "md_report": str(md_p), "gpu_tier": env.gpu.tier}, indent=2))
        return 0

    if args.command == "stage2":
        report = audit_and_stage_dataset(
            raw_dataset_dir=args.raw_dataset,
            workspace_dir=args.workspace,
            character_name=args.character_name,
            trigger_word=args.trigger_word,
            class_word=args.class_word,
            caption_backend=args.caption_backend,
        )
        print(
            json.dumps(
                {
                    "approved_count": report.approved_count,
                    "duplicate_count": report.duplicate_count,
                    "rejected_count": report.rejected_count,
                    "readiness_score": report.readiness_score,
                    "readiness_grade": report.readiness_grade,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "stage3-plan":
        ws = Path(args.workspace)
        ds_json = json.loads((ws / "reports" / "stage2_dataset_quality.json").read_text(encoding="utf-8"))
        env = inspect_environment(local_work_path=ws)
        prof = select_gpu_profile(env, args.architecture)
        cfg = recommend_training_config(
            character_name=ds_json["character_name"],
            trigger_word=ds_json["trigger_word"],
            class_word=ds_json["class_word"],
            approved_image_count=ds_json["approved_count"],
            dataset_readiness_score=ds_json["readiness_score"],
            gpu_profile=prof,
            workspace_dir=ws,
            base_model_path=args.base_model,
        )
        json_p, toml_p, md_p = save_proposed_training_config(cfg, ws)
        print(json.dumps({"config_json": str(json_p), "dataset_toml": str(toml_p), "review_md": str(md_p)}, indent=2))
        return 0

    if args.command == "stage3-confirm":
        ws = Path(args.workspace)
        cfg_data = json.loads((ws / "configs" / f"training_config_{args.architecture}.json").read_text(encoding="utf-8"))
        cfg = TrainingConfig(**cfg_data)
        mgr = StateManager(ws)
        state = mgr.load_or_create(
            run_id=ws.name,
            character_name=cfg.character_name,
            trigger_word=cfg.trigger_word,
            class_word=cfg.class_word,
            architecture=cfg.architecture,
        )
        approved_hash = confirm_training_config(mgr, state, cfg, user_confirmed=args.yes)
        print(json.dumps({"approved_config_hash": approved_hash}, indent=2))
        return 0

    if args.command == "stage3-train":
        ws = Path(args.workspace)
        cfg_data = json.loads((ws / "configs" / f"training_config_{args.architecture}.json").read_text(encoding="utf-8"))
        cfg = TrainingConfig(**cfg_data)
        mgr = StateManager(ws)
        state = mgr.load()
        res = run_training(
            state_mgr=mgr,
            state=state,
            config=cfg,
            dataset_toml_path=ws / "configs" / f"dataset_{args.architecture}.toml",
            sd_scripts_dir=args.sd_scripts_dir,
            dry_run=args.dry_run,
        )
        if not args.dry_run and res.get("metrics_path"):
            pts = load_metrics_jsonl(res["metrics_path"])
            diag = analyze_training_health(
                pts,
                approved_image_count=20,
                effective_batch_size=cfg.train_batch_size * cfg.gradient_accumulation_steps,
                plot_output_path=ws / "reports" / "loss_curve.png",
            )
            res["health_diagnosis"] = diag.to_dict()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "stage5-validate":
        insp = inspect_safetensors_lora(args.lora, expected_architecture=args.architecture)
        print(json.dumps(insp.to_dict(), indent=2, ensure_ascii=False))
        return 0 if insp.compatible_with_draw_things else 2

    if args.command == "stage5-export":
        bundle = export_final_bundle(
            best_checkpoint_path=args.checkpoint,
            workspace_dir=args.workspace,
            character_name=args.character_name,
            trigger_word=args.trigger_word,
            class_word=args.class_word,
            architecture=args.architecture,
            base_model_path=args.base_model,
            recommended_lora_strength=args.strength,
        )
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
