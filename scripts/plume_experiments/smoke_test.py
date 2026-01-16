from __future__ import annotations

import argparse
from pathlib import Path

from scripts.plume_experiments.experiment_configs import load_base_train_config
from scripts.plume_experiments.run_experiments import (
    _import_single_run,
    evaluate_model,
    visualize_model,
    _ensure_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke test for Plume training + saving + inference/visualization."
    )
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="TOTAL_TIMESTEPS")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--viz-episodes", type=int, default=1)
    parser.add_argument("--run-name", type=str, default="smoke_test")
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

    models_root = _ensure_dir(Path("models/plume_experiments") / args.run_name)
    outputs_root = _ensure_dir(Path("outputs/plume_experiments") / args.run_name)
    renders_root = _ensure_dir(Path("renders/plume_experiments") / args.run_name)

    cfg = load_base_train_config()
    cfg["SEED"] = args.seed
    cfg["NUM_SEEDS"] = 1
    cfg["ALG_NAME"] = "transf_qmix_smoke_test"
    cfg["SAVE_PATH"] = str(models_root / "smoke_test_model")
    if args.wandb_mode is not None:
        cfg["WANDB_MODE"] = args.wandb_mode
    if args.wandb_entity is not None:
        cfg["ENTITY"] = args.wandb_entity
    if args.wandb_project is not None:
        cfg["PROJECT"] = args.wandb_project
    cfg["alg"]["TOTAL_TIMESTEPS"] = int(args.timesteps)

    single_run = _import_single_run()
    single_run(cfg)
    import wandb

    wandb.finish()

    save_dir = Path(cfg["SAVE_PATH"]) / "plume"
    model_path = save_dir / f"{cfg['ALG_NAME']}_plume_seed{args.seed}_vmap0.safetensors"
    config_path = save_dir / f"{cfg['ALG_NAME']}_plume_seed{args.seed}_config.yaml"

    evaluate_model(
        model_path=model_path,
        config_path=config_path,
        out_dir=outputs_root / "eval",
        num_episodes=args.eval_episodes,
        seed=args.seed,
    )

    visualize_model(
        model_path=model_path,
        config_path=config_path,
        out_dir=renders_root / "viz",
        episodes=args.viz_episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
