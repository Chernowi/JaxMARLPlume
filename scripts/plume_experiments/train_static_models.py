from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import List

from scripts.plume_experiments.experiment_configs import ModelSpec, default_model_specs
from scripts.plume_experiments.run_experiments import train_model


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _is_dynamic_spec(spec: ModelSpec) -> bool:
    return bool(spec.env_overrides.get("dynamic_mode", False))


def _expected_artifacts(models_root: Path, spec: ModelSpec) -> List[Path]:
    save_dir = models_root / spec.exp_id / "plume"
    model_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_vmap0.safetensors"
    batch_stats_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_vmap0_batch_stats.safetensors"
    config_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_config.yaml"
    return [model_path, batch_stats_path, config_path]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train only the static plume experiment models (no eval/viz/plots)."
    )
    parser.add_argument("--run-name", type=str, default="full_run", help="Run folder name")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override TOTAL_TIMESTEPS for all selected specs",
    )
    parser.add_argument(
        "--include",
        type=str,
        nargs="*",
        default=None,
        help="Optional experiment IDs to train (defaults to all static specs).",
    )
    parser.add_argument("--force", action="store_true", help="Re-train even if artifacts exist")
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Override WANDB_MODE (default: use config.yaml)",
    )
    parser.add_argument("--wandb-entity", type=str, default=None, help="Override wandb entity (default: config.yaml)")
    parser.add_argument("--wandb-project", type=str, default=None, help="Override wandb project (default: config.yaml)")
    args = parser.parse_args()

    specs = default_model_specs(args.run_name)
    if args.include is None:
        selected = [spec for spec in specs.values() if not _is_dynamic_spec(spec)]
    else:
        missing = [exp_id for exp_id in args.include if exp_id not in specs]
        if missing:
            raise SystemExit(f"Unknown experiment IDs: {', '.join(missing)}")
        selected = [specs[exp_id] for exp_id in args.include]

    if args.timesteps is not None:
        selected = [replace(spec, total_timesteps=int(args.timesteps)) for spec in selected]

    models_root = _ensure_dir(Path("models/plume_experiments") / args.run_name)

    for spec in selected:
        artifacts = _expected_artifacts(models_root, spec)
        if not args.force and all(p.exists() for p in artifacts):
            print(f"Skipping {spec.exp_id} (artifacts exist)")
            continue
        print(f"Training {spec.exp_id} ({spec.alg_name})...")
        train_model(
            spec,
            models_root=models_root,
            wandb_mode=args.wandb_mode,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
        )


if __name__ == "__main__":
    main()

