from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib.pyplot as plt
import yaml

from jaxmarl.viz.plume_visualizer import PlumeVisualizer
from scripts.plume_experiments.torch_inference import _require_torch, load_torch_agent


def _ensure_dir(path: os.PathLike | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_config(config_path: os.PathLike | str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def _create_numpy_env(config: Dict[str, Any]):
    from jaxmarl.environments.plume.plume_gym import PlumeGymEnv

    env_kwargs = dict(config.get("ENV_KWARGS", {}))
    return PlumeGymEnv(**env_kwargs)


def _boundary_distance_pixels_np(env: Any, state: Any) -> np.ndarray:
    pos = np.asarray(state.pos)
    x = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, int(env.map_width) - 1)
    y = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, int(env.map_height) - 1)

    step = int(getattr(state, "step", 0))
    frame = np.asarray(env.get_contamination_map(step))  # (H, W)

    x_p1 = np.clip(x + 1, 0, int(env.map_width) - 1)
    x_m1 = np.clip(x - 1, 0, int(env.map_width) - 1)
    y_p1 = np.clip(y + 1, 0, int(env.map_height) - 1)
    y_m1 = np.clip(y - 1, 0, int(env.map_height) - 1)

    contam = frame[y, x]
    c_xp = frame[y, x_p1]
    c_xm = frame[y, x_m1]
    c_yp = frame[y_p1, x]
    c_ym = frame[y_m1, x]

    gx = (c_xp - c_xm) * 0.5
    gy = (c_yp - c_ym) * 0.5
    grad = np.sqrt(gx * gx + gy * gy) + 1e-6

    thr = float(env.boundary_threshold) if bool(getattr(env, "continuous_mode", True)) else float(env.binary_threshold)
    dist = np.abs(contam - thr) / grad
    max_dist = float(max(int(env.map_width), int(env.map_height)))
    return np.clip(dist, 0.0, max_dist).astype(np.float32)


def _collision_counts_np(env: Any, state: Any) -> Tuple[int, int]:
    radius = float(getattr(env, "collision_radius", 0.0))
    if radius <= 0.0:
        return 0, 0

    pos = np.asarray(state.pos, dtype=np.float32)  # (A, 2)
    a = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    aa = int(np.sum(np.triu(dists < radius, 1)))

    return aa, 0


@dataclass(frozen=True)
class EvalSummary:
    num_episodes: int
    episode_length: int
    mean_return: float
    std_return: float
    mean_distance_to_boundary: float
    mean_agent_steps_new_samples: float
    mean_env_steps_new_samples: float
    mean_collisions: float


@dataclass
class EpisodeData:
    states: List[Any]
    rewards: List[float]
    episode_return: float
    sample_count: int


def _copy_gym_state(state):
    from jaxmarl.environments.plume.plume_gym import GymState

    return GymState(
        pos=state.pos.copy(),
        heading=state.heading.copy(),
        prev_contam_state=state.prev_contam_state.copy(),
        contam_time_counter=state.contam_time_counter.copy(),
        contam_noise=state.contam_noise.copy(),
        pos_noise=state.pos_noise.copy(),
        heading_noise=state.heading_noise.copy(),
        comm_mask=state.comm_mask.copy(),
        samples=state.samples.copy(),
        sample_times=state.sample_times.copy(),
        sample_known=state.sample_known.copy(),
        sample_count=state.sample_count,
        sample_write_idx=state.sample_write_idx,
        samples_per_agent=state.samples_per_agent.copy(),
        step=state.step,
        done=state.done.copy(),
        data_file_idx=state.data_file_idx,
        prev_pos=state.prev_pos.copy(),
        init_pos=state.init_pos.copy(),
    )


def run_episodes_batch_torch(
    *,
    model_path: os.PathLike | str,
    config_path: os.PathLike | str,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_episodes: int = 100,
    seed: int = 0,
    num_trajectory_episodes: int = 0,
    device: str = "cpu",
) -> Tuple[Dict[str, Any], EvalSummary, Optional[List[EpisodeData]]]:
    torch = _require_torch()
    cfg = _load_config(config_path)
    alg = cfg.get("alg", {})
    config = {**cfg, **alg}
    config.setdefault("ENV_KWARGS", {})
    config.setdefault("WANDB_MODE", "disabled")
    config.setdefault("WANDB_ONLINE_REPORT", False)

    if env_overrides:
        config["ENV_KWARGS"] = {**config["ENV_KWARGS"], **env_overrides}

    np_env = _create_numpy_env(config)
    agent = load_torch_agent(model_path=model_path, config=config, device=device)

    hidden_dim = int(config["AGENT_HIDDEN_DIM"])
    num_agents = int(np_env.num_agents)
    max_steps = int(np_env.max_steps)

    all_returns: List[float] = []
    all_distances: List[float] = []
    all_agent_steps_new_samples: List[int] = []
    all_env_steps_new_samples: List[int] = []
    all_collisions: List[int] = []
    all_final_sample_counts: List[int] = []
    all_total_samples_added: List[int] = []

    num_trajectory_episodes = int(num_trajectory_episodes)
    if num_trajectory_episodes < 0:
        raise ValueError("num_trajectory_episodes must be >= 0")
    episode_data_list: Optional[List[EpisodeData]] = [] if num_trajectory_episodes > 0 else None

    for ep_idx in range(int(num_episodes)):
        ep_seed = int(seed) + ep_idx
        obs, _ = np_env.reset(seed=ep_seed)

        hs = agent.init_hidden(num_agents)
        episode_return = 0.0
        distance_sum = 0.0
        distance_count = 0
        agent_steps_new_samples = 0
        env_steps_new_samples = 0
        collisions = 0

        prev_samples_per_agent = np_env.state.samples_per_agent.copy()

        store_this_episode = episode_data_list is not None and ep_idx < num_trajectory_episodes
        if store_this_episode:
            states_seq = [_copy_gym_state(np_env.state)]
            rewards_seq: List[float] = []

        dones = np.zeros((num_agents,), dtype=bool)

        for _ in range(max_steps):
            obs_list = [obs[f"agent_{i}"] for i in range(num_agents)]
            obs_array = np.stack(obs_list, axis=0).astype(np.float32)  # (A, E, D)

            obs_t = torch.from_numpy(obs_array).to(device=device)
            resets_t = torch.from_numpy(dones).to(device=device)

            with torch.no_grad():
                hs, q = agent(hs=hs, obs=obs_t, resets=resets_t)
            actions_array = torch.argmax(q[:, 0, :], dim=-1).to("cpu").numpy().astype(np.int32)
            actions = {f"agent_{i}": int(actions_array[i]) for i in range(num_agents)}

            obs, rewards_dict, dones_dict, _info = np_env.step(actions)

            # Team reward (sum over agents), consistent with JAX `rewards["__all__"]`.
            step_reward = float(sum(rewards_dict.values()))
            episode_return += step_reward

            new_samples_per_agent = np_env.state.samples_per_agent
            delta = new_samples_per_agent - prev_samples_per_agent
            prev_samples_per_agent = new_samples_per_agent.copy()

            agent_steps_new_samples += int(np.sum(delta > 0))
            env_steps_new_samples += int(np.sum(delta) > 0)

            aa, ab = _collision_counts_np(np_env, np_env.state)
            collisions += aa + ab

            dist = _boundary_distance_pixels_np(np_env, np_env.state)
            distance_sum += float(np.mean(dist))
            distance_count += 1

            if store_this_episode:
                states_seq.append(_copy_gym_state(np_env.state))
                rewards_seq.append(step_reward)

            dones = np.array([dones_dict[f"agent_{i}"] for i in range(num_agents)])
            if dones_dict["__all__"]:
                break

        mean_dist_ep = float(distance_sum / max(distance_count, 1))
        all_returns.append(float(episode_return))
        all_distances.append(mean_dist_ep)
        all_agent_steps_new_samples.append(int(agent_steps_new_samples))
        all_env_steps_new_samples.append(int(env_steps_new_samples))
        all_collisions.append(int(collisions))
        all_final_sample_counts.append(int(np_env.state.sample_count))
        all_total_samples_added.append(int(np_env.state.samples_per_agent.sum()))

        if store_this_episode and episode_data_list is not None:
            episode_data_list.append(
                EpisodeData(
                    states=states_seq,
                    rewards=rewards_seq,
                    episode_return=float(episode_return),
                    sample_count=int(np_env.state.sample_count),
                )
            )

    returns_np = np.asarray(all_returns, dtype=np.float32)
    summary = EvalSummary(
        num_episodes=int(num_episodes),
        episode_length=max_steps,
        mean_return=float(returns_np.mean()),
        std_return=float(returns_np.std()),
        mean_distance_to_boundary=float(np.mean(all_distances)),
        mean_agent_steps_new_samples=float(np.mean(all_agent_steps_new_samples)),
        mean_env_steps_new_samples=float(np.mean(all_env_steps_new_samples)),
        mean_collisions=float(np.mean(all_collisions)),
    )

    episodes = []
    for i in range(int(num_episodes)):
        episodes.append(
            {
                "episode_idx": i,
                "return": float(all_returns[i]),
                "mean_distance_to_boundary": float(all_distances[i]),
                "agent_steps_new_samples": int(all_agent_steps_new_samples[i]),
                "env_steps_new_samples": int(all_env_steps_new_samples[i]),
                "collisions": int(all_collisions[i]),
                "final_sample_count": int(all_final_sample_counts[i]),
                "total_samples_added": int(all_total_samples_added[i]),
            }
        )

    payload: Dict[str, Any] = {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "env_overrides": env_overrides or {},
        "summary": summary.__dict__,
        "episodes": episodes,
    }
    return payload, summary, episode_data_list


def _plot_eval(metrics: Dict[str, Any], out_path: os.PathLike | str) -> None:
    episodes = metrics["episodes"]
    returns = np.array([e["return"] for e in episodes], dtype=np.float32)
    dist = np.array([e["mean_distance_to_boundary"] for e in episodes], dtype=np.float32)
    samples = np.array([e["total_samples_added"] for e in episodes], dtype=np.float32)
    collisions = np.array([e["collisions"] for e in episodes], dtype=np.float32)

    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs = axs.reshape(-1)

    axs[0].hist(returns, bins=10, color="#4C72B0")
    axs[0].set_title("Episode Returns")
    axs[0].set_xlabel("Return")
    axs[0].set_ylabel("Count")

    axs[1].hist(dist, bins=10, color="#55A868")
    axs[1].set_title("Mean Distance To Boundary")
    axs[1].set_xlabel("Pixels")
    axs[1].set_ylabel("Count")

    axs[2].hist(samples, bins=10, color="#C44E52")
    axs[2].set_title("Total Samples Added")
    axs[2].set_xlabel("Samples")
    axs[2].set_ylabel("Count")

    axs[3].hist(collisions, bins=10, color="#8172B2")
    axs[3].set_title("Collision Events")
    axs[3].set_xlabel("Events")
    axs[3].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_episode_gif_numpy_env(
    *,
    episode_data: EpisodeData,
    config_path: os.PathLike | str,
    out_path: os.PathLike | str,
    env_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    cfg = _load_config(config_path)
    alg = cfg.get("alg", {})
    config = {**cfg, **alg}
    config.setdefault("ENV_KWARGS", {})
    if env_overrides:
        config["ENV_KWARGS"] = {**config["ENV_KWARGS"], **env_overrides}

    env = _create_numpy_env(config)
    show_proximity_sensors = bool(getattr(env, "use_proximity_sensors", True))
    visualizer = PlumeVisualizer(
        env=env,
        state_seq=episode_data.states,
        reward_seq=episode_data.rewards,
        show_proximity_sensors=show_proximity_sensors,
        show_exclusion_radius=True,
        show_communication=True,
    )
    visualizer.animate(save_fname=str(out_path), view=False)
    fig = getattr(visualizer, "_fig", None)
    if fig is not None:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved plume model checkpoint (PyTorch inference).")
    parser.add_argument("--model", type=str, required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to saved config.yaml")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to write metrics/plots")
    parser.add_argument("--num-episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing outputs (e.g., episode_XX.gif)",
    )
    parser.add_argument(
        "--env-overrides",
        type=str,
        default=None,
        help="Optional JSON dict merged into ENV_KWARGS before evaluation",
    )
    parser.add_argument(
        "--viz-out-dir",
        type=str,
        default=None,
        help="Directory to write GIF visualizations (if specified, will store trajectories)",
    )
    parser.add_argument("--num-viz-episodes", type=int, default=5, help="Number of episodes to visualize")
    parser.add_argument("--viz-only", action="store_true", help="Only generate visualizations, don't write eval metrics")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device (e.g. cpu, cuda).",
    )
    args = parser.parse_args()

    env_overrides = json.loads(args.env_overrides) if args.env_overrides else None
    out_dir = _ensure_dir(args.out_dir)

    viz_out_dir = Path(args.viz_out_dir) if args.viz_out_dir else None
    if args.viz_only and viz_out_dir is None:
        raise SystemExit("--viz-only requires --viz-out-dir")
    if viz_out_dir is not None:
        _ensure_dir(viz_out_dir)

    num_trajectory_episodes = int(args.num_viz_episodes) if viz_out_dir is not None else 0
    payload, _summary, episode_data_list = run_episodes_batch_torch(
        model_path=args.model,
        config_path=args.config,
        env_overrides=env_overrides,
        num_episodes=int(args.num_episodes),
        seed=int(args.seed),
        num_trajectory_episodes=num_trajectory_episodes,
        device=str(args.device),
    )

    if not args.viz_only:
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(payload["episodes"][0].keys()))
            writer.writeheader()
            writer.writerows(payload["episodes"])
        _plot_eval(payload, out_dir / "metrics.png")

    if viz_out_dir is not None and episode_data_list is not None:
        num_to_viz = min(int(args.num_viz_episodes), len(episode_data_list))
        print(f"Generating {num_to_viz} GIF visualizations...")
        for i in range(num_to_viz):
            out_path = viz_out_dir / f"episode_{i:02d}.gif"
            if out_path.exists() and not args.force:
                continue
            generate_episode_gif_numpy_env(
                episode_data=episode_data_list[i],
                config_path=args.config,
                out_path=out_path,
                env_overrides=env_overrides,
            )


if __name__ == "__main__":
    main()
