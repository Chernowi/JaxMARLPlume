from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from scripts.plume_experiments.experiment_configs import (
    COMM_LOSS_LARGE,
    COMM_LOSS_MEDIUM,
    COMM_LOSS_SMALL,
    COMM_RADIUS_LONG,
    COMM_RADIUS_MEDIUM,
    COMM_RADIUS_SHORT,
    DEFAULT_DYNAMIC_DATA_DIR,
    DEFAULT_STATIC_DATA_PATH,
    DYNAMIC_ENV_COMMON_OVERRIDES,
    NOISE_LARGE,
    NOISE_MEDIUM,
    NOISE_SMALL,
    ModelSpec,
    default_model_specs,
    load_base_train_config,
)
from scripts.plume_experiments.plotting import plot_compare_bar, plot_compare_lines


class Progress:
    def __init__(self, path: os.PathLike | str):
        self.path = Path(path)
        self.data: Dict[str, Any] = {"version": 1, "completed": {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def is_done(self, task_id: str) -> bool:
        return task_id in self.data.get("completed", {})

    def mark_done(self, task_id: str, meta: Optional[Dict[str, Any]] = None) -> None:
        self.data.setdefault("completed", {})[task_id] = meta or {}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def _ensure_dir(path: os.PathLike | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _expected_artifacts(models_root: Path, spec: ModelSpec) -> Dict[str, Path]:
    save_dir = models_root / spec.exp_id / "plume"
    model_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_vmap0.safetensors"
    batch_stats_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_vmap0_batch_stats.safetensors"
    config_path = save_dir / f"{spec.alg_name}_plume_seed{spec.seed}_config.yaml"
    return {
        "save_dir": save_dir,
        "model_path": model_path,
        "batch_stats_path": batch_stats_path,
        "config_path": config_path,
    }


def _import_single_run():
    from baselines.QLearning.transf_qmix import single_run

    return single_run


def _import_evaluate_checkpoint():
    from scripts.plume_experiments.eval_model import evaluate_checkpoint

    return evaluate_checkpoint


def train_model(
    spec: ModelSpec,
    *,
    models_root: Path,
    wandb_mode: Optional[str] = None,
    wandb_entity: Optional[str] = None,
    wandb_project: Optional[str] = None,
) -> Dict[str, Path]:
    artifacts = _expected_artifacts(models_root, spec)
    _ensure_dir(artifacts["save_dir"])

    cfg = load_base_train_config()
    cfg["SEED"] = spec.seed
    cfg["NUM_SEEDS"] = spec.num_seeds
    cfg["ALG_NAME"] = spec.alg_name
    cfg["SAVE_PATH"] = str(models_root / spec.exp_id)
    if wandb_mode is not None:
        cfg["WANDB_MODE"] = wandb_mode
    if wandb_entity is not None:
        cfg["ENTITY"] = wandb_entity
    if wandb_project is not None:
        cfg["PROJECT"] = wandb_project

    cfg_alg = cfg.get("alg", {})
    cfg_alg["TOTAL_TIMESTEPS"] = int(spec.total_timesteps)
    if getattr(spec, "alg_overrides", None):
        cfg_alg = {**cfg_alg, **spec.alg_overrides}
    cfg_alg.setdefault("ENV_KWARGS", {})
    cfg_alg["ENV_KWARGS"] = {**cfg_alg["ENV_KWARGS"], **spec.env_overrides}

    if spec.init_model_path is not None:
        cfg_alg["INIT_MODEL_PATH"] = str(spec.init_model_path)
        if spec.init_batch_stats_path is not None:
            cfg_alg["INIT_BATCH_STATS_PATH"] = str(spec.init_batch_stats_path)
        if spec.init_timesteps is not None:
            cfg_alg["INIT_TIMESTEPS"] = int(spec.init_timesteps)
        if spec.init_updates is not None:
            cfg_alg["INIT_UPDATES"] = int(spec.init_updates)
        if spec.init_train_state_step is not None:
            cfg_alg["INIT_TRAIN_STATE_STEP"] = int(spec.init_train_state_step)

        if (
            "INIT_TIMESTEPS" not in cfg_alg
            and "INIT_UPDATES" not in cfg_alg
            and "INIT_TRAIN_STATE_STEP" not in cfg_alg
        ):
            import re
            from omegaconf import OmegaConf

            init_cfg_path = re.sub(r"_vmap\d+\.safetensors$", "_config.yaml", str(spec.init_model_path))
            if init_cfg_path != str(spec.init_model_path) and os.path.exists(init_cfg_path):
                try:
                    init_cfg = OmegaConf.to_container(OmegaConf.load(init_cfg_path), resolve=True)  # type: ignore[assignment]
                    num_envs = int(init_cfg.get("NUM_ENVS") or init_cfg.get("alg", {}).get("NUM_ENVS", 1))
                    num_steps = int(init_cfg.get("NUM_STEPS") or init_cfg.get("alg", {}).get("NUM_STEPS", 1))
                    total_ts = int(init_cfg.get("TOTAL_TIMESTEPS") or init_cfg.get("alg", {}).get("TOTAL_TIMESTEPS", 0))
                    n_mini = int(init_cfg.get("N_MINI_UPDATES") or init_cfg.get("alg", {}).get("N_MINI_UPDATES", 1))
                    num_updates = total_ts // max(num_steps, 1) // max(num_envs, 1)
                    cfg_alg["INIT_TIMESTEPS"] = int(num_updates * num_steps)
                    cfg_alg["INIT_UPDATES"] = int(num_updates)
                    cfg_alg["INIT_TRAIN_STATE_STEP"] = int(num_updates * n_mini)
                except Exception as e:
                    print(
                        f"Warning: failed to infer INIT_* counters from {init_cfg_path}: {e}. "
                        "Continuing without INIT_* (training will restart schedules from 0)."
                    )

    cfg["alg"] = cfg_alg

    # Run training in a fresh subprocess by default to avoid GPU OOM caused by
    # long-lived JAX processes holding onto compiled executables/device buffers.
    use_subprocess = os.environ.get("PLUME_TRAIN_SUBPROCESS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    if use_subprocess:
        cfg_path = artifacts["save_dir"] / f"{spec.alg_name}_train_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "scripts.plume_experiments.train_single_run",
            "--config-json",
            str(cfg_path),
        ]
        env = os.environ.copy()
        env.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        subprocess.run(cmd, check=True, env=env)
    else:
        single_run = _import_single_run()
        single_run(cfg)
        import wandb

        wandb.finish()

    for key in ("model_path", "config_path"):
        if not artifacts[key].exists():
            raise FileNotFoundError(f"Expected artifact not found: {artifacts[key]}")
    return artifacts


def _import_run_episodes_batch():
    from scripts.plume_experiments.eval_model import run_episodes_batch

    return run_episodes_batch


def _import_generate_episode_gif():
    from scripts.plume_experiments.eval_model import generate_episode_gif

    return generate_episode_gif


def evaluate_and_visualize_model(
    *,
    model_path: Path,
    config_path: Path,
    eval_out_dir: Path,
    viz_out_dir: Optional[Path] = None,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_eval_episodes: int = 100,
    num_viz_episodes: int = 5,
    seed: int = 0,
    inference_mode: str = "numpy",
    force: bool = False,
) -> None:
    """
    Run batch evaluation and visualization in a single pass.
    
    This is much faster than the previous approach which reloaded the model
    for each visualization episode. Now we:
    1. Run all episodes at once in batch mode
    2. Collect trajectory data for the first `num_viz_episodes` episodes
    3. Generate GIFs from the cached trajectory data
    4. Save evaluation metrics
    
    Args:
        model_path: Path to the model checkpoint
        config_path: Path to the model config
        eval_out_dir: Directory to write evaluation metrics
        viz_out_dir: Directory to write GIF visualizations (if None, skip viz)
        env_overrides: Optional environment parameter overrides
        num_eval_episodes: Number of episodes for evaluation (default: 100)
        num_viz_episodes: Number of episodes to visualize (default: 5)
        seed: Random seed
    """
    _ensure_dir(eval_out_dir)
    if viz_out_dir is not None:
        _ensure_dir(viz_out_dir)
    
    # Determine if we need to store trajectories for visualization.
    wants_viz = viz_out_dir is not None and num_viz_episodes > 0
    num_trajectory_episodes = num_viz_episodes if wants_viz else 0
    
    # Run in subprocess to avoid GPU memory issues
    use_subprocess = os.environ.get("PLUME_EVAL_SUBPROCESS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    
    if use_subprocess:
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("PLUME_EVAL_LOG_EVERY", "10")
        if env.get("PLUME_EVAL_USE_GPU", "0").strip().lower() not in {"1", "true", "yes"}:
            env["JAX_PLATFORMS"] = "cpu"
            env["JAX_PLATFORM_NAME"] = "cpu"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

        # If the user requests JAX eval + GIF visualizations, split into:
        # - Fast metrics pass with JAX backend (no trajectories/GIFs)
        # - Small viz-only pass with NumPy backend (few episodes, produces GIFs)
        if wants_viz and inference_mode == "jax":
            eval_cmd = [
                sys.executable,
                "-m",
                "scripts.plume_experiments.eval_model",
                "--model",
                str(model_path),
                "--config",
                str(config_path),
                "--out-dir",
                str(eval_out_dir),
                "--num-episodes",
                str(num_eval_episodes),
                "--seed",
                str(seed),
                "--inference-mode",
                "jax",
            ]
            if env_overrides:
                eval_cmd.extend(["--env-overrides", json.dumps(env_overrides)])
            if force:
                eval_cmd.append("--force")
            subprocess.run(eval_cmd, check=True, env=env)

            viz_cmd = [
                sys.executable,
                "-m",
                "scripts.plume_experiments.eval_model",
                "--model",
                str(model_path),
                "--config",
                str(config_path),
                "--out-dir",
                str(eval_out_dir),
                "--num-episodes",
                str(num_viz_episodes),
                "--seed",
                str(seed),
                "--inference-mode",
                "numpy",
                "--viz-out-dir",
                str(viz_out_dir),
                "--num-viz-episodes",
                str(num_viz_episodes),
                "--viz-only",
            ]
            if env_overrides:
                viz_cmd.extend(["--env-overrides", json.dumps(env_overrides)])
            if force:
                viz_cmd.append("--force")
            subprocess.run(viz_cmd, check=True, env=env)
            return

        module = "scripts.plume_experiments.eval_model_torch" if inference_mode == "torch" else "scripts.plume_experiments.eval_model"
        cmd = [
            sys.executable,
            "-m",
            module,
            "--model",
            str(model_path),
            "--config",
            str(config_path),
            "--out-dir",
            str(eval_out_dir),
            "--num-episodes",
            str(num_eval_episodes),
            "--seed",
            str(seed),
        ]
        if inference_mode != "torch":
            cmd.extend(["--inference-mode", str(inference_mode)])
        if env_overrides:
            cmd.extend(["--env-overrides", json.dumps(env_overrides)])
        if num_trajectory_episodes > 0:
            cmd.extend(["--viz-out-dir", str(viz_out_dir)])
            cmd.extend(["--num-viz-episodes", str(num_viz_episodes)])
        if force:
            cmd.append("--force")

        subprocess.run(cmd, check=True, env=env)
        return

    if inference_mode == "torch":
        from scripts.plume_experiments.eval_model_torch import generate_episode_gif_numpy_env, run_episodes_batch_torch

        payload, _summary, episode_data_list = run_episodes_batch_torch(
            model_path=str(model_path),
            config_path=str(config_path),
            env_overrides=env_overrides,
            num_episodes=num_eval_episodes,
            seed=seed,
            num_trajectory_episodes=num_trajectory_episodes,
            device="cpu",
        )

        with open(eval_out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        import csv

        with open(eval_out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(payload["episodes"][0].keys()))
            writer.writeheader()
            writer.writerows(payload["episodes"])

        if num_trajectory_episodes > 0 and episode_data_list is not None and viz_out_dir is not None:
            for i in range(min(num_viz_episodes, len(episode_data_list))):
                out_path = viz_out_dir / f"episode_{i:02d}.gif"
                if force or not out_path.exists():
                    generate_episode_gif_numpy_env(
                        episode_data=episode_data_list[i],
                        config_path=str(config_path),
                        out_path=str(out_path),
                        env_overrides=env_overrides,
                    )
        return

    # Direct in-process execution
    run_episodes_batch = _import_run_episodes_batch()
    generate_episode_gif = _import_generate_episode_gif()
    
    payload, summary, episode_data_list = run_episodes_batch(
        model_path=str(model_path),
        config_path=str(config_path),
        env_overrides=env_overrides,
        num_episodes=num_eval_episodes,
        seed=seed,
        num_trajectory_episodes=num_trajectory_episodes,
    )
    
    # Write metrics
    with open(eval_out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    
    import csv
    with open(eval_out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(payload["episodes"][0].keys()))
        writer.writeheader()
        writer.writerows(payload["episodes"])
    
    # Generate visualizations
    if num_trajectory_episodes > 0 and episode_data_list is not None and viz_out_dir is not None:
        for i in range(min(num_viz_episodes, len(episode_data_list))):
            out_path = viz_out_dir / f"episode_{i:02d}.gif"
            if force or not out_path.exists():
                generate_episode_gif(
                    episode_data=episode_data_list[i],
                    config_path=str(config_path),
                    out_path=str(out_path),
                    env_overrides=env_overrides,
                )


def visualize_model(
    *,
    model_path: Path,
    config_path: Path,
    out_dir: Path,
    episodes: int = 5,
    seed: int = 0,
    env_overrides: Optional[Dict[str, Any]] = None,
    inference_mode: str = "numpy",
    force: bool = False,
) -> None:
    """
    Generate visualizations for a trained model.
    
    This now uses batch inference to run all episodes at once, then generates
    GIFs from the cached trajectory data. Much faster than the previous approach
    which reloaded the model for each episode.
    """
    _ensure_dir(out_dir)
    if inference_mode == "jax":
        inference_mode = "numpy"
    
    if not force:
        # Check if all episodes already exist
        all_exist = all((out_dir / f"episode_{i:02d}.gif").exists() for i in range(episodes))
        if all_exist:
            return
    
    use_subprocess = os.environ.get("PLUME_VIZ_SUBPROCESS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    
    if use_subprocess:
        module = "scripts.plume_experiments.eval_model_torch" if inference_mode == "torch" else "scripts.plume_experiments.eval_model"
        cmd = [
            sys.executable,
            "-m",
            module,
            "--model",
            str(model_path),
            "--config",
            str(config_path),
            "--out-dir",
            str(out_dir),  # We'll use this for temp metrics
            "--num-episodes",
            str(episodes),
            "--seed",
            str(seed),
            "--viz-out-dir",
            str(out_dir),
            "--num-viz-episodes",
            str(episodes),
            "--viz-only",
        ]
        if inference_mode != "torch":
            cmd.extend(["--inference-mode", str(inference_mode)])
        if env_overrides:
            cmd.extend(["--env-overrides", json.dumps(env_overrides)])
        if force:
            cmd.append("--force")

        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("PLUME_EVAL_LOG_EVERY", "10")
        if env.get("PLUME_VIZ_USE_GPU", "0").strip().lower() not in {"1", "true", "yes"}:
            env["JAX_PLATFORM_NAME"] = "cpu"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        subprocess.run(cmd, check=True, env=env)
        return

    if inference_mode == "torch":
        from scripts.plume_experiments.eval_model_torch import generate_episode_gif_numpy_env, run_episodes_batch_torch

        payload, _summary, episode_data_list = run_episodes_batch_torch(
            model_path=str(model_path),
            config_path=str(config_path),
            env_overrides=env_overrides,
            num_episodes=episodes,
            seed=seed,
            num_trajectory_episodes=episodes,
            device="cpu",
        )

        if episode_data_list is not None:
            for i in range(min(episodes, len(episode_data_list))):
                out_path = out_dir / f"episode_{i:02d}.gif"
                if force or not out_path.exists():
                    generate_episode_gif_numpy_env(
                        episode_data=episode_data_list[i],
                        config_path=str(config_path),
                        out_path=str(out_path),
                        env_overrides=env_overrides,
                    )
        return
    
    # Direct in-process execution
    run_episodes_batch = _import_run_episodes_batch()
    generate_episode_gif = _import_generate_episode_gif()
    
    payload, summary, episode_data_list = run_episodes_batch(
        model_path=str(model_path),
        config_path=str(config_path),
        env_overrides=env_overrides,
        num_episodes=episodes,
        seed=seed,
        num_trajectory_episodes=episodes,
    )
    
    if episode_data_list is not None:
        for i in range(min(episodes, len(episode_data_list))):
            out_path = out_dir / f"episode_{i:02d}.gif"
            if force or not out_path.exists():
                generate_episode_gif(
                    episode_data=episode_data_list[i],
                    config_path=str(config_path),
                    out_path=str(out_path),
                    env_overrides=env_overrides,
                )


def _read_summary(metrics_json: Path) -> Dict[str, Any]:
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    return payload["summary"]


def evaluate_model(
    *,
    model_path: Path,
    config_path: Path,
    out_dir: Path,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_episodes: int = 100,
    seed: int = 0,
    inference_mode: str = "numpy",
) -> None:
    _ensure_dir(out_dir)
    use_subprocess = os.environ.get("PLUME_EVAL_SUBPROCESS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    if use_subprocess:
        module = "scripts.plume_experiments.eval_model_torch" if inference_mode == "torch" else "scripts.plume_experiments.eval_model"
        cmd = [
            sys.executable,
            "-m",
            module,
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
        if inference_mode != "torch":
            cmd.extend(["--inference-mode", str(inference_mode)])
        if env_overrides:
            cmd.extend(["--env-overrides", json.dumps(env_overrides)])

        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("PLUME_EVAL_LOG_EVERY", "10")
        if env.get("PLUME_EVAL_USE_GPU", "0").strip().lower() not in {"1", "true", "yes"}:
            env["JAX_PLATFORMS"] = "cpu"
            env["JAX_PLATFORM_NAME"] = "cpu"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        subprocess.run(cmd, check=True, env=env)
        return

    if inference_mode == "jax":
        evaluate_checkpoint = _import_evaluate_checkpoint()
        evaluate_checkpoint(
            model_path=str(model_path),
            config_path=str(config_path),
            out_dir=str(out_dir),
            env_overrides=env_overrides,
            num_episodes=num_episodes,
            seed=seed,
        )
        return
    if inference_mode == "torch":
        from scripts.plume_experiments.eval_model_torch import run_episodes_batch_torch

        payload, _summary, _episode_data_list = run_episodes_batch_torch(
            model_path=str(model_path),
            config_path=str(config_path),
            env_overrides=env_overrides,
            num_episodes=num_episodes,
            seed=seed,
            num_trajectory_episodes=0,
            device="cpu",
        )

        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        import csv

        with open(out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(payload["episodes"][0].keys()))
            writer.writeheader()
            writer.writerows(payload["episodes"])
        return

    run_episodes_batch = _import_run_episodes_batch()
    payload, _summary, _episode_data_list = run_episodes_batch(
        model_path=str(model_path),
        config_path=str(config_path),
        env_overrides=env_overrides,
        num_episodes=num_episodes,
        seed=seed,
        num_trajectory_episodes=0,
    )

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    import csv

    with open(out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(payload["episodes"][0].keys()))
        writer.writeheader()
        writer.writerows(payload["episodes"])


def run_task(
    progress: Progress,
    task_id: str,
    *,
    force: bool,
    fn,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    if not force and progress.is_done(task_id):
        return
    print(f"==> {task_id}", flush=True)
    fn()
    progress.mark_done(task_id, meta or {})
    print(f"<== {task_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run plume experiments sequentially (resumable).")
    parser.add_argument("--run-name", type=str, default="full_run", help="Run folder name")
    parser.add_argument(
        "--inference-mode",
        type=str,
        default="numpy",
        choices=["jax", "numpy", "torch"],
        help="Inference backend for evaluation and visualization (visualizations always use the NumPy env).",
    )
    parser.add_argument("--num-eval-episodes", type=int, default=100, help="Evaluation episodes per condition")
    parser.add_argument("--num-viz-episodes", type=int, default=5, help="Visualization episodes per condition")
    parser.add_argument(
        "--train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train missing models",
    )
    parser.add_argument(
        "--eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run evaluation metrics",
    )
    parser.add_argument(
        "--viz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate GIF visualizations",
    )
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate summary plots under outputs/.../summary",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Shortcut for --no-train --eval --no-viz --plots",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Shortcut for --no-train --no-eval --viz --no-plots",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Shortcut for --train --no-eval --no-viz --no-plots",
    )
    parser.add_argument("--force", action="store_true", help="Re-run tasks even if marked complete")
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

    if sum(bool(x) for x in (args.eval_only, args.viz_only, args.train_only)) > 1:
        raise SystemExit("Choose at most one of --eval-only, --viz-only, or --train-only.")

    do_train = bool(args.train)
    do_eval = bool(args.eval)
    do_viz = bool(args.viz)
    do_plots = bool(args.plots)

    if args.eval_only:
        do_train = False
        do_eval = True
        do_viz = False
        do_plots = True

    if args.viz_only:
        do_train = False
        do_eval = False
        do_viz = True
        do_plots = False

    if args.train_only:
        do_train = True
        do_eval = False
        do_viz = False
        do_plots = False

    run_name = args.run_name
    models_root = _ensure_dir(Path("models/plume_experiments") / run_name)
    outputs_root = _ensure_dir(Path("outputs/plume_experiments") / run_name)
    renders_root = _ensure_dir(Path("renders/plume_experiments") / run_name)
    _ensure_dir(outputs_root / "summary")
    progress = Progress(outputs_root / "progress.json")

    specs = default_model_specs(run_name)

    # ---- Training experiments ----
    def _train_viz_eval(spec: ModelSpec) -> Tuple[Path, Path]:
        artifacts = _expected_artifacts(models_root, spec)
        model_path = artifacts["model_path"]
        config_path = artifacts["config_path"]

        def train():
            if model_path.exists() and config_path.exists():
                return
            if not do_train:
                raise FileNotFoundError(
                    f"Missing model artifacts for {spec.exp_id}; re-run with --train to create them."
                )
            train_model(
                spec,
                models_root=models_root,
                wandb_mode=args.wandb_mode,
                wandb_entity=args.wandb_entity,
                wandb_project=args.wandb_project,
            )

        if do_train:
            run_task(
                progress,
                f"{spec.exp_id}:train",
                force=args.force,
                fn=train,
                meta={"spec": asdict(spec), "artifacts": {k: str(v) for k, v in artifacts.items()}},
            )
        else:
            if not (model_path.exists() and config_path.exists()):
                train()

        eval_task_id = f"{spec.exp_id}:eval"
        viz_task_id = f"{spec.exp_id}:viz"

        eval_dir = outputs_root / spec.exp_id / "eval"
        viz_dir = renders_root / spec.exp_id

        def eval_fn():
            if do_viz and (args.force or not progress.is_done(viz_task_id)):
                evaluate_and_visualize_model(
                    model_path=model_path,
                    config_path=config_path,
                    eval_out_dir=eval_dir,
                    viz_out_dir=viz_dir,
                    num_eval_episodes=args.num_eval_episodes,
                    num_viz_episodes=args.num_viz_episodes,
                    seed=spec.seed,
                    inference_mode=args.inference_mode,
                    force=args.force,
                )
                progress.mark_done(viz_task_id)
                return

            evaluate_model(
                model_path=model_path,
                config_path=config_path,
                out_dir=eval_dir,
                num_episodes=args.num_eval_episodes,
                seed=spec.seed,
                inference_mode=args.inference_mode,
            )

        def viz_fn():
            visualize_model(
                model_path=model_path,
                config_path=config_path,
                out_dir=viz_dir,
                episodes=args.num_viz_episodes,
                seed=spec.seed,
                inference_mode=args.inference_mode,
                force=args.force,
            )

        if do_eval:
            run_task(progress, eval_task_id, force=args.force, fn=eval_fn)

        if do_viz and not do_eval:
            run_task(progress, viz_task_id, force=args.force, fn=viz_fn)

        if do_eval and do_viz and not args.force and progress.is_done(eval_task_id) and not progress.is_done(viz_task_id):
            run_task(progress, viz_task_id, force=False, fn=viz_fn)
        return model_path, config_path

    # 2) Binary
    _train_viz_eval(specs["exp02_binary"])

    # 3) Continuous (base)
    base_model_path, base_config_path = _train_viz_eval(specs["exp03_continuous"])

    # 4) Compare binary vs continuous
    def exp04_plot():
        s_bin = _read_summary(outputs_root / "exp02_binary" / "eval" / "metrics.json")
        s_cont = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        plot_compare_bar(
            labels=["Binary", "Continuous"],
            values=[s_bin["mean_return"], s_cont["mean_return"]],
            title="Binary vs Continuous Observations (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp04_binary_vs_continuous.png",
            show_error_bars=False,
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp04:plot", force=args.force, fn=exp04_plot)

    # 5) No proximity sensors
    _train_viz_eval(specs["exp05_no_prox"])

    def exp05_plot():
        s_base = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        s_no_prox = _read_summary(outputs_root / "exp05_no_prox" / "eval" / "metrics.json")
        plot_compare_bar(
            labels=["With Proximity", "No Proximity"],
            values=[s_base["mean_return"], s_no_prox["mean_return"]],
            title="Effect of Proximity Sensors (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp05_prox_on_vs_off.png",
            show_error_bars=False,
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp05:plot", force=args.force, fn=exp05_plot)

    # 6) Dynamic
    dynamic_model_path, dynamic_config_path = _train_viz_eval(specs["exp06_dynamic"])

    # 18) Dynamic (multi-source)
    _train_viz_eval(specs["exp18_dynamic_multi_source"])

    def exp18_plot():
        s_dynamic = _read_summary(outputs_root / "exp06_dynamic" / "eval" / "metrics.json")
        s_multi = _read_summary(outputs_root / "exp18_dynamic_multi_source" / "eval" / "metrics.json")
        plot_compare_bar(
            labels=["Single-source", "Multi-source"],
            values=[s_dynamic["mean_return"], s_multi["mean_return"]],
            title="Dynamic Training: Single-Source vs Multi-Source (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp18_dynamic_multi_source_training.png",
            show_error_bars=False,
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp18:plot", force=args.force, fn=exp18_plot)

    # 19) Random spawn positions (static + dynamic + dynamic multi-source)
    spec19_static = specs["exp19_static_random_spawn"]
    spec19_dyn = specs["exp19_dynamic_random_spawn"]
    spec19_multi = specs["exp19_dynamic_multi_source_random_spawn"]
    _train_viz_eval(spec19_static)
    _train_viz_eval(spec19_dyn)
    _train_viz_eval(spec19_multi)

    def exp19_plot():
        s_static_boundary = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        s_dynamic_boundary = _read_summary(outputs_root / "exp06_dynamic" / "eval" / "metrics.json")
        s_multi_boundary = _read_summary(outputs_root / "exp18_dynamic_multi_source" / "eval" / "metrics.json")

        s_static_random = _read_summary(outputs_root / spec19_static.exp_id / "eval" / "metrics.json")
        s_dynamic_random = _read_summary(outputs_root / spec19_dyn.exp_id / "eval" / "metrics.json")
        s_multi_random = _read_summary(outputs_root / spec19_multi.exp_id / "eval" / "metrics.json")

        from scripts.plume_experiments.plotting import plot_grouped_bar

        plot_grouped_bar(
            x_labels=["Static", "Dynamic (single)", "Dynamic (multi)"],
            series={
                "Boundary spawn": [
                    float(s_static_boundary["mean_return"]),
                    float(s_dynamic_boundary["mean_return"]),
                    float(s_multi_boundary["mean_return"]),
                ],
                "Random spawn": [
                    float(s_static_random["mean_return"]),
                    float(s_dynamic_random["mean_return"]),
                    float(s_multi_random["mean_return"]),
                ],
            },
            title="Do Agents Learn with Random Spawning? (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp19_random_spawn_vs_boundary.png",
            formats=("png",),
            value_label_fmt="{:.2f}",
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp19:plot", force=args.force, fn=exp19_plot)

    # 20-22) Final long training runs (150M steps)
    _train_viz_eval(specs["exp20_final_static_150m"])
    _train_viz_eval(specs["exp21_final_dynamic_150m"])
    _train_viz_eval(specs["exp22_final_dynamic_multi_source_150m"])

    # 23-25) Final long training runs (150M steps) with random spawning
    _train_viz_eval(specs["exp23_final_static_random_spawn_150m"])
    _train_viz_eval(specs["exp24_final_dynamic_random_spawn_150m"])
    _train_viz_eval(specs["exp25_final_dynamic_multi_source_random_spawn_150m"])

    # 7) Static model -> Dynamic env
    # Keep cross-eval aligned with the dynamic training env parameters.
    exp07_env_overrides = {
        "dynamic_mode": True,
        "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
        "data_key": "contamination",
        **DYNAMIC_ENV_COMMON_OVERRIDES,
    }

    exp07_eval_task = "exp07:eval"
    exp07_viz_task = "exp07:viz"
    exp07_eval_dir = outputs_root / "exp07_static_on_dynamic" / "eval"
    exp07_viz_dir = renders_root / "exp07_static_on_dynamic"

    def exp07_eval_fn():
        if do_viz and (args.force or not progress.is_done(exp07_viz_task)):
            evaluate_and_visualize_model(
                model_path=base_model_path,
                config_path=base_config_path,
                eval_out_dir=exp07_eval_dir,
                viz_out_dir=exp07_viz_dir,
                env_overrides=exp07_env_overrides,
                num_eval_episodes=args.num_eval_episodes,
                num_viz_episodes=args.num_viz_episodes,
                seed=0,
                inference_mode=args.inference_mode,
                force=args.force,
            )
            progress.mark_done(exp07_viz_task)
            return

        evaluate_model(
            model_path=base_model_path,
            config_path=base_config_path,
            out_dir=exp07_eval_dir,
            env_overrides=exp07_env_overrides,
            num_episodes=args.num_eval_episodes,
            seed=0,
            inference_mode=args.inference_mode,
        )

    def exp07_viz_fn():
        visualize_model(
            model_path=base_model_path,
            config_path=base_config_path,
            out_dir=exp07_viz_dir,
            episodes=args.num_viz_episodes,
            seed=0,
            env_overrides=exp07_env_overrides,
            inference_mode=args.inference_mode,
            force=args.force,
        )

    if do_eval:
        run_task(progress, exp07_eval_task, force=args.force, fn=exp07_eval_fn)
    if do_viz and not do_eval:
        run_task(progress, exp07_viz_task, force=args.force, fn=exp07_viz_fn)
    if do_eval and do_viz and not args.force and progress.is_done(exp07_eval_task) and not progress.is_done(exp07_viz_task):
        run_task(progress, exp07_viz_task, force=False, fn=exp07_viz_fn)

    # 8) Dynamic model -> Static env
    # Note: Static env uses speed=10 (default), so we test dynamic model at that speed
    exp08_env_overrides = {
        "dynamic_mode": False,
        "data_path": str(DEFAULT_STATIC_DATA_PATH),
        "data_key": "contamination",
        "contamination_mode": "continuous",
        "speed": 10.0,  # Static env speed (default)
    }

    exp08_eval_task = "exp08:eval"
    exp08_viz_task = "exp08:viz"
    exp08_eval_dir = outputs_root / "exp08_dynamic_on_static" / "eval"
    exp08_viz_dir = renders_root / "exp08_dynamic_on_static"

    def exp08_eval_fn():
        if do_viz and (args.force or not progress.is_done(exp08_viz_task)):
            evaluate_and_visualize_model(
                model_path=dynamic_model_path,
                config_path=dynamic_config_path,
                eval_out_dir=exp08_eval_dir,
                viz_out_dir=exp08_viz_dir,
                env_overrides=exp08_env_overrides,
                num_eval_episodes=args.num_eval_episodes,
                num_viz_episodes=args.num_viz_episodes,
                seed=0,
                inference_mode=args.inference_mode,
                force=args.force,
            )
            progress.mark_done(exp08_viz_task)
            return

        evaluate_model(
            model_path=dynamic_model_path,
            config_path=dynamic_config_path,
            out_dir=exp08_eval_dir,
            env_overrides=exp08_env_overrides,
            num_episodes=args.num_eval_episodes,
            seed=0,
            inference_mode=args.inference_mode,
        )

    def exp08_viz_fn():
        visualize_model(
            model_path=dynamic_model_path,
            config_path=dynamic_config_path,
            out_dir=exp08_viz_dir,
            episodes=args.num_viz_episodes,
            seed=0,
            env_overrides=exp08_env_overrides,
            inference_mode=args.inference_mode,
            force=args.force,
        )

    if do_eval:
        run_task(progress, exp08_eval_task, force=args.force, fn=exp08_eval_fn)
    if do_viz and not do_eval:
        run_task(progress, exp08_viz_task, force=args.force, fn=exp08_viz_fn)
    if do_eval and do_viz and not args.force and progress.is_done(exp08_eval_task) and not progress.is_done(exp08_viz_task):
        run_task(progress, exp08_viz_task, force=False, fn=exp08_viz_fn)

    # Exp07/Exp08 Plot: Cross-evaluation (absolute returns)
    def exp07_08_plot():
        s_static_on_static = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        s_dynamic_on_dynamic = _read_summary(outputs_root / "exp06_dynamic" / "eval" / "metrics.json")
        s_static_on_dynamic = _read_summary(outputs_root / "exp07_static_on_dynamic" / "eval" / "metrics.json")
        s_dynamic_on_static = _read_summary(outputs_root / "exp08_dynamic_on_static" / "eval" / "metrics.json")

        from scripts.plume_experiments.plotting import plot_grouped_bar

        plot_grouped_bar(
            x_labels=["Tested on Dynamic", "Tested on Static"],
            series={
                "Baseline (trained on target env)": [
                    float(s_dynamic_on_dynamic["mean_return"]),
                    float(s_static_on_static["mean_return"]),
                ],
                "Transfer (trained on other env)": [
                    float(s_static_on_dynamic["mean_return"]),
                    float(s_dynamic_on_static["mean_return"]),
                ],
            },
            title="Static vs Dynamic Cross-Evaluation (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp07_08_cross_evaluation.png",
            formats=("png",),
            value_label_fmt="{:.2f}",
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp07_08:plot", force=args.force, fn=exp07_08_plot)

    # 10) Sample longevity sweep (dynamic)
    spec10_short = specs["exp10_dynamic_longevity_short"]
    spec10_med = specs["exp10_dynamic_longevity_medium"]
    spec10_long = specs["exp10_dynamic_longevity_long"]
    _train_viz_eval(spec10_short)
    _train_viz_eval(spec10_med)
    _train_viz_eval(spec10_long)

    def exp10_plot():
        s_short = _read_summary(outputs_root / spec10_short.exp_id / "eval" / "metrics.json")
        s_med = _read_summary(outputs_root / spec10_med.exp_id / "eval" / "metrics.json")
        s_long = _read_summary(outputs_root / spec10_long.exp_id / "eval" / "metrics.json")
        plot_compare_bar(
            labels=["20%", "40%", "60%"],
            values=[s_short["mean_return"], s_med["mean_return"], s_long["mean_return"]],
            title="Sample Longevity Sweep (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp10_sample_longevity.png",
            show_error_bars=False,
            palette="sequential",
        )

    if do_plots:
        run_task(progress, "exp10:plot", force=args.force, fn=exp10_plot)

    # 11) Encircling task visual evaluation (reuse exp10_short model; extra renders)
    def exp11_viz():
        artifacts = _expected_artifacts(models_root, spec10_short)
        visualize_model(
            model_path=artifacts["model_path"],
            config_path=artifacts["config_path"],
            out_dir=renders_root / "exp11_encircling_task",
            episodes=5,
            seed=123,
            inference_mode=args.inference_mode,
            force=args.force,
        )

    if do_viz:
        run_task(progress, "exp11:viz", force=args.force, fn=exp11_viz)

    # 12) Noise robustness (base model, inference only)
    noise_levels = [("small", NOISE_SMALL), ("medium", NOISE_MEDIUM), ("large", NOISE_LARGE)]
    for tag, scales in noise_levels:
        eval_task_id = f"exp12_noise:{tag}:eval"
        viz_task_id = f"exp12_noise:{tag}:viz"
        eval_dir = outputs_root / "exp12_noise" / tag
        viz_dir = renders_root / "exp12_noise" / tag

        env_overrides = {
            "enable_sensor_noise": True,
            "sensor_noise_type": "gaussian",
            "sensor_noise_clip": True,
            "enable_location_noise": True,
            "location_noise_type": "gaussian",
            "location_noise_clip": True,
            **scales,
        }

        def _eval_fn(env_overrides=env_overrides, eval_dir=eval_dir, viz_dir=viz_dir, viz_task_id=viz_task_id):
            if do_viz and (args.force or not progress.is_done(viz_task_id)):
                evaluate_and_visualize_model(
                    model_path=base_model_path,
                    config_path=base_config_path,
                    eval_out_dir=eval_dir,
                    viz_out_dir=viz_dir,
                    env_overrides=env_overrides,
                    num_eval_episodes=args.num_eval_episodes,
                    num_viz_episodes=args.num_viz_episodes,
                    seed=0,
                    inference_mode=args.inference_mode,
                    force=args.force,
                )
                progress.mark_done(viz_task_id)
                return

            evaluate_model(
                model_path=base_model_path,
                config_path=base_config_path,
                out_dir=eval_dir,
                env_overrides=env_overrides,
                num_episodes=args.num_eval_episodes,
                seed=0,
                inference_mode=args.inference_mode,
            )

        def _viz_fn(env_overrides=env_overrides, viz_dir=viz_dir):
            visualize_model(
                model_path=base_model_path,
                config_path=base_config_path,
                out_dir=viz_dir,
                episodes=args.num_viz_episodes,
                seed=0,
                env_overrides=env_overrides,
                inference_mode=args.inference_mode,
                force=args.force,
            )

        if do_eval:
            run_task(progress, eval_task_id, force=args.force, fn=_eval_fn)
        if do_viz and not do_eval:
            run_task(progress, viz_task_id, force=args.force, fn=_viz_fn)
        if do_eval and do_viz and not args.force and progress.is_done(eval_task_id) and not progress.is_done(viz_task_id):
            run_task(progress, viz_task_id, force=False, fn=_viz_fn)

    def exp12_plot():
        base_return = float(_read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")["mean_return"])
        noise_returns = {
            tag: float(_read_summary(outputs_root / "exp12_noise" / tag / "metrics.json")["mean_return"])
            for tag, _ in noise_levels
        }
        plot_compare_bar(
            labels=["default", "small", "medium", "large"],
            values=[base_return, noise_returns["small"], noise_returns["medium"], noise_returns["large"]],
            title="Noise Robustness (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp12_noise_robustness.png",
            show_error_bars=False,
            palette="sequential",
        )

    if do_plots:
        run_task(progress, "exp12:plot", force=args.force, fn=exp12_plot)

    # 13) Communication distance sweep
    spec13_short = specs["exp13_comm_short"]
    spec13_med = specs["exp13_comm_medium"]
    spec13_long = specs["exp13_comm_long"]
    _train_viz_eval(spec13_short)
    _train_viz_eval(spec13_med)
    _train_viz_eval(spec13_long)

    def exp13_plot():
        s_base = _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")
        s_short = _read_summary(outputs_root / spec13_short.exp_id / "eval" / "metrics.json")
        s_med = _read_summary(outputs_root / spec13_med.exp_id / "eval" / "metrics.json")
        s_long = _read_summary(outputs_root / spec13_long.exp_id / "eval" / "metrics.json")
        plot_compare_bar(
            labels=[
                f"Short ({COMM_RADIUS_SHORT})",
                f"Medium ({COMM_RADIUS_MEDIUM})",
                f"Base (1000)",
                f"Long ({COMM_RADIUS_LONG})",
            ],
            values=[s_short["mean_return"], s_med["mean_return"], s_base["mean_return"], s_long["mean_return"]],
            title="Communication Radius Sweep (Mean Return)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp13_comm_radius.png",
            show_error_bars=False,
            palette="sequential",
        )

    if do_plots:
        run_task(progress, "exp13:plot_with_base", force=args.force, fn=exp13_plot)

    # 14) Communication loss robustness (base model, inference only)
    comm_loss_levels = [("small", COMM_LOSS_SMALL), ("medium", COMM_LOSS_MEDIUM), ("large", COMM_LOSS_LARGE)]
    for tag, prob in comm_loss_levels:
        task_id = f"exp14_comm_loss:{tag}"

        def _mk_eval(prob=prob, tag=tag):
            evaluate_model(
                model_path=base_model_path,
                config_path=base_config_path,
                out_dir=outputs_root / "exp14_comm_loss" / tag,
                env_overrides={"comm_loss_prob": prob},
                num_episodes=args.num_eval_episodes,
                seed=0,
                inference_mode=args.inference_mode,
            )

        if do_eval:
            run_task(progress, task_id, force=args.force, fn=_mk_eval)

    def exp14_plot():
        plot_compare_lines(
            x_labels=["default", *[tag for tag, _ in comm_loss_levels]],
            series={
                "base": [
                    _read_summary(outputs_root / "exp03_continuous" / "eval" / "metrics.json")["mean_return"],
                    *[
                        _read_summary(outputs_root / "exp14_comm_loss" / tag / "metrics.json")["mean_return"]
                        for tag, _ in comm_loss_levels
                    ],
                ],
            },
            title="Communication Loss Robustness (Base Model)",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp14_comm_loss_robustness.png",
        )

    if do_plots:
        run_task(progress, "exp14:plot", force=args.force, fn=exp14_plot)

    # 15) Train with medium noise + compare vs exp12
    noise_trained_model_path, noise_trained_config_path = _train_viz_eval(specs["exp15_noise_trained_medium"])

    for tag, scales in noise_levels:
        task_id = f"exp15_eval_noise:{tag}"

        def _mk_eval(scales=scales, tag=tag):
            evaluate_model(
                model_path=noise_trained_model_path,
                config_path=noise_trained_config_path,
                out_dir=outputs_root / "exp15_noise_trained" / tag,
                env_overrides={
                    "enable_sensor_noise": True,
                    "sensor_noise_type": "gaussian",
                    "sensor_noise_clip": True,
                    "enable_location_noise": True,
                    "location_noise_type": "gaussian",
                    "location_noise_clip": True,
                    **scales,
                },
                num_episodes=args.num_eval_episodes,
                seed=0,
                inference_mode=args.inference_mode,
            )

        if do_eval:
            run_task(progress, task_id, force=args.force, fn=_mk_eval)

    def exp15_plot():
        base_vals = [
            _read_summary(outputs_root / "exp12_noise" / tag / "metrics.json")["mean_return"]
            for tag, _ in noise_levels
        ]
        trained_vals = [
            _read_summary(outputs_root / "exp15_noise_trained" / tag / "metrics.json")["mean_return"]
            for tag, _ in noise_levels
        ]
        plot_compare_lines(
            x_labels=[tag for tag, _ in noise_levels],
            series={"base": base_vals, "noise_trained": trained_vals},
            title="Does Noise Training Improve Robustness?",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp15_noise_training_comparison.png",
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp15:plot", force=args.force, fn=exp15_plot)

    # 16) Train with medium comm loss + compare vs exp14
    comm_loss_trained_model_path, comm_loss_trained_config_path = _train_viz_eval(
        specs["exp16_comm_loss_trained_medium"]
    )

    for tag, prob in comm_loss_levels:
        task_id = f"exp16_eval_comm_loss:{tag}"

        def _mk_eval(prob=prob, tag=tag):
            evaluate_model(
                model_path=comm_loss_trained_model_path,
                config_path=comm_loss_trained_config_path,
                out_dir=outputs_root / "exp16_comm_loss_trained" / tag,
                env_overrides={"comm_loss_prob": prob},
                num_episodes=args.num_eval_episodes,
                seed=0,
                inference_mode=args.inference_mode,
            )

        if do_eval:
            run_task(progress, task_id, force=args.force, fn=_mk_eval)

    def exp16_plot():
        base_vals = [
            _read_summary(outputs_root / "exp14_comm_loss" / tag / "metrics.json")["mean_return"]
            for tag, _ in comm_loss_levels
        ]
        trained_vals = [
            _read_summary(outputs_root / "exp16_comm_loss_trained" / tag / "metrics.json")["mean_return"]
            for tag, _ in comm_loss_levels
        ]
        plot_compare_lines(
            x_labels=[tag for tag, _ in comm_loss_levels],
            series={"base": base_vals, "comm_loss_trained": trained_vals},
            title="Does Comm-Loss Training Improve Robustness?",
            ylabel="Mean Return",
            out_path=outputs_root / "summary" / "exp16_comm_loss_training_comparison.png",
            palette="paired",
        )

    if do_plots:
        run_task(progress, "exp16:plot", force=args.force, fn=exp16_plot)

    # 17) Collision-penalty curriculum (fine-tune base model)
    spec17 = specs.get("exp17_collision_curriculum")
    if spec17 is not None:
        _train_viz_eval(spec17)

        def exp17_eval_base_high_penalty():
            evaluate_model(
                model_path=base_model_path,
                config_path=base_config_path,
                out_dir=outputs_root / "exp17_base_high_penalty" / "eval",
                env_overrides=spec17.env_overrides,
                num_episodes=args.num_eval_episodes,
                seed=0,
                inference_mode=args.inference_mode,
            )

        if do_eval:
            run_task(progress, "exp17:eval_base_high_penalty", force=args.force, fn=exp17_eval_base_high_penalty)

        def exp17_plot():
            s_base = _read_summary(outputs_root / "exp17_base_high_penalty" / "eval" / "metrics.json")
            s_curr = _read_summary(outputs_root / spec17.exp_id / "eval" / "metrics.json")

            plot_compare_bar(
                labels=["Base (penalty=-1.0)", "Fine-tuned"],
                values=[s_base["mean_collisions"], s_curr["mean_collisions"]],
                title="Collision Penalty Curriculum (Mean Collisions)",
                ylabel="Mean Collisions",
                out_path=outputs_root / "summary" / "exp17_collision_curriculum_collisions.png",
                show_error_bars=False,
                palette="paired",
            )

            plot_compare_bar(
                labels=["Base (penalty=-1.0)", "Fine-tuned"],
                values=[s_base["mean_return"], s_curr["mean_return"]],
                title="Collision Penalty Curriculum (Mean Return)",
                ylabel="Mean Return",
                out_path=outputs_root / "summary" / "exp17_collision_curriculum_returns.png",
                show_error_bars=False,
                palette="paired",
            )

        if do_plots:
            run_task(progress, "exp17:plot", force=args.force, fn=exp17_plot)


if __name__ == "__main__":
    main()
