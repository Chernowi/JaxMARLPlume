#!/usr/bin/env python
"""
Run only exp07, exp08 visualizations and exp09 comparison plot.
Assumes models from exp03_continuous and exp06_dynamic are already trained.

Usage:
    python -m scripts.plume_experiments.run_exp07_08_09 --run-name full_run
    python -m scripts.plume_experiments.run_exp07_08_09 --run-name full_run --force  # re-run even if done
    python -m scripts.plume_experiments.run_exp07_08_09 --run-name full_run --skip-eval  # only viz + plot
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from scripts.plume_experiments.experiment_configs import (
    DEFAULT_DYNAMIC_DATA_DIR,
    DEFAULT_STATIC_DATA_PATH,
    DYNAMIC_ENV_COMMON_OVERRIDES,
)
from scripts.plume_experiments.plotting import plot_compare_bar


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_summary(metrics_json: Path) -> Dict[str, Any]:
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    return payload["summary"]


def visualize_model(
    *,
    model_path: Path,
    config_path: Path,
    out_dir: Path,
    episodes: int = 5,
    seed: int = 0,
    env_overrides: Optional[Dict[str, Any]] = None,
    force: bool = False,
) -> None:
    _ensure_dir(out_dir)
    for i in range(episodes):
        out_path = out_dir / f"episode_{i:02d}.gif"
        if out_path.exists() and not force:
            print(f"  Skipping {out_path} (exists)")
            continue
        print(f"  Generating {out_path}...")
        cmd = [
            "python",
            "visualize_plume.py",
            "--model",
            str(model_path),
            "--config",
            str(config_path),
            "--episodes",
            "1",
            "--seed",
            str(seed + i),
            "--output",
            str(out_path),
            "--no-show",
            "--simple",
        ]
        if env_overrides:
            cmd.extend(["--env-overrides", json.dumps(env_overrides)])
        env = os.environ.copy()
        if env.get("PLUME_VIZ_USE_GPU", "0").strip().lower() not in {"1", "true", "yes"}:
            env["JAX_PLATFORM_NAME"] = "cpu"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        subprocess.run(cmd, check=True, env=env)


def evaluate_model(
    *,
    model_path: Path,
    config_path: Path,
    out_dir: Path,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_episodes: int = 16,
    seed: int = 0,
) -> None:
    _ensure_dir(out_dir)
    cmd = [
        "python",
        "-m",
        "scripts.plume_experiments.eval_model",
        "--model",
        str(model_path),
        "--config",
        str(config_path),
        "--out-dir",
        str(out_dir),
        "--num-episodes",
        str(num_episodes),
        "--seed",
        str(seed),
    ]
    if env_overrides:
        cmd.extend(["--env-overrides", json.dumps(env_overrides)])

    env = os.environ.copy()
    if env.get("PLUME_EVAL_USE_GPU", "0").strip().lower() not in {"1", "true", "yes"}:
        env["JAX_PLATFORMS"] = "cpu"
        env["JAX_PLATFORM_NAME"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exp07/08 viz and exp09 plot only.")
    parser.add_argument("--run-name", type=str, default="full_run", help="Run folder name")
    parser.add_argument("--num-eval-episodes", type=int, default=16, help="Evaluation episodes")
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs exist")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation, only viz + plot")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization, only eval + plot")
    parser.add_argument("--only-plot", action="store_true", help="Only generate the comparison plot")
    args = parser.parse_args()

    run_name = args.run_name
    models_root = Path("models/plume_experiments") / run_name
    outputs_root = Path("outputs/plume_experiments") / run_name
    renders_root = Path("renders/plume_experiments") / run_name
    _ensure_dir(outputs_root / "summary")

    # Model paths (from exp03_continuous - static, and exp06_dynamic)
    base_model_path = models_root / "exp03_continuous" / "plume" / "transf_qmix_exp03_continuous_plume_seed0_vmap0.safetensors"
    base_config_path = models_root / "exp03_continuous" / "plume" / "transf_qmix_exp03_continuous_plume_seed0_config.yaml"
    dynamic_model_path = models_root / "exp06_dynamic" / "plume" / "transf_qmix_exp06_dynamic_plume_seed0_vmap0.safetensors"
    dynamic_config_path = models_root / "exp06_dynamic" / "plume" / "transf_qmix_exp06_dynamic_plume_seed0_config.yaml"

    # Check models exist
    for p, name in [
        (base_model_path, "exp03_continuous model"),
        (base_config_path, "exp03_continuous config"),
        (dynamic_model_path, "exp06_dynamic model"),
        (dynamic_config_path, "exp06_dynamic config"),
    ]:
        if not p.exists():
            print(f"ERROR: {name} not found at {p}")
            print("Make sure you have trained exp03_continuous and exp06_dynamic first.")
            return

    # Environment overrides
    exp07_env_overrides = {
        "dynamic_mode": True,
        "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
        "data_key": "contamination",
        **DYNAMIC_ENV_COMMON_OVERRIDES,
    }
    exp08_env_overrides = {
        "dynamic_mode": False,
        "data_path": str(DEFAULT_STATIC_DATA_PATH),
        "data_key": "contamination",
        "contamination_mode": "continuous",
        "speed": 10.0,  # Static env speed (default)
    }

    if not args.only_plot:
        # --- Exp07: Static model -> Dynamic env ---
        if not args.skip_eval:
            exp07_metrics = outputs_root / "exp07_static_on_dynamic" / "eval" / "metrics.json"
            if not exp07_metrics.exists() or args.force:
                print("\n=== Exp07: Evaluating static model on dynamic env ===")
                evaluate_model(
                    model_path=base_model_path,
                    config_path=base_config_path,
                    out_dir=outputs_root / "exp07_static_on_dynamic" / "eval",
                    env_overrides=exp07_env_overrides,
                    num_episodes=args.num_eval_episodes,
                    seed=0,
                )
            else:
                print(f"\n=== Exp07 eval: Skipping (exists: {exp07_metrics}) ===")

        if not args.skip_viz:
            print("\n=== Exp07: Visualizing static model on dynamic env ===")
            visualize_model(
                model_path=base_model_path,
                config_path=base_config_path,
                out_dir=renders_root / "exp07_static_on_dynamic",
                episodes=5,
                seed=0,
                env_overrides=exp07_env_overrides,
                force=args.force,
            )

        # --- Exp08: Dynamic model -> Static env ---
        if not args.skip_eval:
            exp08_metrics = outputs_root / "exp08_dynamic_on_static" / "eval" / "metrics.json"
            if not exp08_metrics.exists() or args.force:
                print("\n=== Exp08: Evaluating dynamic model on static env ===")
                evaluate_model(
                    model_path=dynamic_model_path,
                    config_path=dynamic_config_path,
                    out_dir=outputs_root / "exp08_dynamic_on_static" / "eval",
                    env_overrides=exp08_env_overrides,
                    num_episodes=args.num_eval_episodes,
                    seed=0,
                )
            else:
                print(f"\n=== Exp08 eval: Skipping (exists: {exp08_metrics}) ===")

        if not args.skip_viz:
            print("\n=== Exp08: Visualizing dynamic model on static env ===")
            visualize_model(
                model_path=dynamic_model_path,
                config_path=dynamic_config_path,
                out_dir=renders_root / "exp08_dynamic_on_static",
                episodes=5,
                seed=0,
                env_overrides=exp08_env_overrides,
                force=args.force,
            )

    # --- Exp09: Comparison plot ---
    print("\n=== Exp09: Generating cross-evaluation comparison plot ===")
    try:
        s_static_on_static = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        s_static_on_dynamic = _read_summary(outputs_root / "exp07_static_on_dynamic" / "eval" / "metrics.json")
        s_dynamic_on_dynamic = _read_summary(outputs_root / "exp06_dynamic" / "eval" / "metrics.json")
        s_dynamic_on_static = _read_summary(outputs_root / "exp08_dynamic_on_static" / "eval" / "metrics.json")

        out_path = outputs_root / "summary" / "exp09_static_vs_dynamic_cross_eval.png"
        plot_compare_bar(
            labels=[
                "Static→Static",
                "Static→Dynamic",
                "Dynamic→Dynamic",
                "Dynamic→Static",
            ],
            values=[
                s_static_on_static["mean_return"],
                s_static_on_dynamic["mean_return"],
                s_dynamic_on_dynamic["mean_return"],
                s_dynamic_on_static["mean_return"],
            ],
            title="Exp09: Static vs Dynamic Environment Cross-Evaluation",
            ylabel="Mean Return",
            out_path=out_path,
            show_error_bars=False,
        )
        print(f"  Saved plot to {out_path}")
    except FileNotFoundError as e:
        print(f"  ERROR: Missing metrics file: {e}")
        print("  Make sure exp03, exp06, exp07, and exp08 evaluations have been run.")

    print("\n=== Done! ===")
    print(f"  Visualizations: {renders_root}")
    print(f"  Plot: {outputs_root / 'summary' / 'exp09_static_vs_dynamic_cross_eval.png'}")


if __name__ == "__main__":
    main()
