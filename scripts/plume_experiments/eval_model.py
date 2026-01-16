from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "y", "on"}


# Default to CPU execution for this script unless the user explicitly opts into GPU.
# This also avoids some environments with CUDA plugins installed but no GPUs.
if not _truthy_env("PLUME_EVAL_USE_GPU") and not _truthy_env("PLUME_VIZ_USE_GPU"):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    # Suppress noisy plugin initialization errors (e.g., CUDA plugin with no device).
    for logger_name in ("jax", "jax._src", "jax._src.xla_bridge"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from jaxmarl.wrappers.baselines import load_params
from jaxmarl.wrappers.transformers import TransformersCTRolloutManager
from jaxmarl.environments.plume.metrics import boundary_distance_pixels, collision_counts
from baselines.QLearning.transf_qmix import TransformerAgent, ScannedTransformer, env_from_config


def _unwrap_base_env(env: Any) -> Any:
    base = env
    while hasattr(base, "_env"):
        base = base._env
    return base


def _ensure_dir(path: os.PathLike | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_config(config_path: os.PathLike | str) -> Dict[str, Any]:
    cfg = OmegaConf.load(str(config_path))
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def _load_checkpoint(model_path: os.PathLike | str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    params_all = load_params(model_path)
    agent_params = params_all.get("agent", params_all)

    batch_stats_path = str(model_path).replace(".safetensors", "_batch_stats.safetensors")
    if os.path.exists(batch_stats_path):
        batch_stats_all = load_params(batch_stats_path)
        agent_batch_stats = batch_stats_all.get("agent", {})
    else:
        agent_batch_stats = {}
    return agent_params, agent_batch_stats


def _init_agent(
    config: Dict[str, Any],
    env: Any,
    agent_batch_stats: Dict[str, Any],
) -> Tuple[TransformerAgent, Dict[str, Any]]:
    agent = TransformerAgent(
        action_dim=env.num_actions,
        hidden_dim=config["AGENT_HIDDEN_DIM"],
        init_scale_emb=config["AGENT_INIT_SCALE"],
        init_scale_transf=config["AGENT_INIT_SCALE"],
        init_scale_q=config["AGENT_INIT_SCALE"],
        transf_num_layers=config["AGENT_TRANSF_NUM_LAYERS"],
        transf_num_heads=config["AGENT_TRANSF_NUM_HEADS"],
        transf_dim_feedforward=config["AGENT_TRANSF_DIM_FF"],
        transf_dropout_prob=0.0,
        deterministic=True,
        use_fast_attention=bool(config.get("USE_FAST_ATTENTION", False)),
        scale_inputs=bool(config.get("SCALE_INPUTS", True)),
        relu_emb=bool(config.get("EMBEDDER_USE_RELU", True)),
    )

    if agent_batch_stats:
        return agent, agent_batch_stats

    key = jax.random.PRNGKey(0)
    n_entities = env.num_agents
    obs_dim = env.observation_spaces[env.agents[0]].shape[-1]
    init_hs = ScannedTransformer.initialize_carry(config["AGENT_HIDDEN_DIM"], 1, 1)
    init_x = (
        jnp.zeros((1, 1, n_entities, obs_dim), dtype=jnp.float32),
        jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    init_vars = agent.init(key, init_hs, init_x, train=False)
    return agent, init_vars.get("batch_stats", {})


def _boundary_distance_pixels(base_env: Any, env_state: Any) -> jnp.ndarray:
    return boundary_distance_pixels(base_env, env_state)


def _collision_counts(base_env: Any, env_state: Any) -> Tuple[jnp.ndarray, jnp.ndarray]:
    return collision_counts(base_env, env_state)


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
    """Container for episode trajectory data needed for visualization."""
    states: List[Any]  # List of env states per step
    rewards: List[float]  # Reward per step
    episode_return: float
    sample_count: int


def _create_numpy_env(config: Dict[str, Any]):
    """Create a NumPy version of the Plume environment for faster inference."""
    from jaxmarl.environments.plume.plume_gym import PlumeGymEnv
    
    env_kwargs = dict(config.get("ENV_KWARGS", {}))
    return PlumeGymEnv(**env_kwargs)


def run_episodes_batch(
    *,
    model_path: os.PathLike | str,
    config_path: os.PathLike | str,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_episodes: int = 16,
    seed: int = 0,
    num_trajectory_episodes: int = 0,
) -> Tuple[Dict[str, Any], EvalSummary, Optional[List[EpisodeData]]]:
    """
    Run inference on a trained model checkpoint using the NumPy environment.
    
    This uses the NumPy-based PlumeGymEnv for inference, which is faster than
    JAX for sequential episode execution. Episodes are run one at a time but
    the model is only loaded once.
    
    If num_trajectory_episodes > 0, also returns a list of EpisodeData objects
    (for the first N episodes) containing the per-step states and rewards needed
    for visualization.
    
    Returns:
        Tuple of (payload_dict, EvalSummary, Optional[List[EpisodeData]])
    """
    cfg = _load_config(config_path)
    alg = cfg.get("alg", {})
    config = {**cfg, **alg}
    config.setdefault("ENV_KWARGS", {})
    config.setdefault("WANDB_MODE", "disabled")
    config.setdefault("WANDB_ONLINE_REPORT", False)

    if env_overrides:
        config["ENV_KWARGS"] = {**config["ENV_KWARGS"], **env_overrides}

    log_every = int(os.environ.get("PLUME_EVAL_LOG_EVERY", "10"))
    if log_every != 0:
        print(f"[plume-eval] Loading checkpoint: {model_path}", flush=True)

    # Load model parameters (JAX-based)
    agent_params, agent_batch_stats = _load_checkpoint(model_path)

    if log_every != 0:
        print("[plume-eval] Initializing agent/env...", flush=True)

    # Create a JAX environment just to initialize the agent with correct dimensions
    env_jax, _ = env_from_config(dict(config))
    base_env_jax = _unwrap_base_env(env_jax)
    agent, agent_batch_stats = _init_agent(config, base_env_jax, agent_batch_stats)
    
    # Create NumPy environment for inference
    np_env = _create_numpy_env(config)

    if log_every != 0:
        print(
            f"[plume-eval] Running {num_episodes} episodes (max_steps={np_env.max_steps}, num_agents={np_env.num_agents})",
            flush=True,
        )
    
    hidden_dim = config["AGENT_HIDDEN_DIM"]
    num_agents = np_env.num_agents
    max_steps = np_env.max_steps

    start_time = time.perf_counter()
    
    # Results storage
    all_returns = []
    all_distances = []
    all_agent_steps_new_samples = []
    all_env_steps_new_samples = []
    all_collisions = []
    all_final_sample_counts = []
    all_total_samples_added = []
    
    num_trajectory_episodes = int(num_trajectory_episodes)
    if num_trajectory_episodes < 0:
        raise ValueError("num_trajectory_episodes must be >= 0")
    episode_data_list: Optional[List[EpisodeData]] = [] if num_trajectory_episodes > 0 else None
    
    for ep_idx in range(num_episodes):
        if log_every > 0 and (ep_idx % log_every == 0):
            elapsed_s = time.perf_counter() - start_time
            rate = (ep_idx / elapsed_s) if elapsed_s > 0 else 0.0
            print(f"[plume-eval] Episode {ep_idx}/{num_episodes} ({rate:.2f} eps/s)", flush=True)

        ep_seed = seed + ep_idx
        obs, _ = np_env.reset(seed=ep_seed)
        
        # Initialize hidden state for this episode
        hidden_state = ScannedTransformer.initialize_carry(hidden_dim, num_agents, 1)
        
        episode_return = 0.0
        distance_sum = 0.0
        distance_count = 0
        agent_steps_new_samples = 0
        env_steps_new_samples = 0
        collisions = 0
        
        prev_samples_per_agent = np_env.state.samples_per_agent.copy()
        
        store_this_episode = episode_data_list is not None and ep_idx < num_trajectory_episodes

        # Store trajectory data if requested
        if store_this_episode:
            states_seq = [_copy_gym_state(np_env.state)]
            rewards_seq = []
        
        dones = np.zeros((num_agents,), dtype=bool)
        
        for _ in range(max_steps):
            # Format observations for the agent
            # obs is Dict[str, np.ndarray] where each is (n_entities, obs_dim)
            # We need shape (1, num_agents, n_entities, obs_dim)
            obs_list = [obs[f"agent_{i}"] for i in range(num_agents)]
            obs_array = np.stack(obs_list, axis=0)  # (num_agents, n_entities, obs_dim)
            obs_array = obs_array[np.newaxis, ...]  # (1, num_agents, n_entities, obs_dim)
            
            dones_array = dones[np.newaxis, :]  # (1, num_agents)
            
            # Convert to JAX arrays for model inference
            obs_jax = jnp.array(obs_array)
            dones_jax = jnp.array(dones_array)
            
            # Get actions from agent
            hidden_state, q_vals = agent.apply(
                {"params": agent_params, "batch_stats": agent_batch_stats},
                hidden_state,
                (obs_jax, dones_jax),
                train=False,
            )
            
            # Extract actions: q_vals shape is (1, num_agents, 1, num_actions)
            q = np.array(q_vals[0, :, 0, :])  # (num_agents, num_actions)
            actions_array = np.argmax(q, axis=-1).astype(np.int32)
            actions = {f"agent_{i}": int(actions_array[i]) for i in range(num_agents)}
            
            # Step the NumPy environment
            obs, rewards_dict, dones_dict, info = np_env.step(actions)
            
            # Accumulate metrics (team reward, consistent with JAX `rewards["__all__"]`)
            step_reward = float(sum(rewards_dict.values()))
            episode_return += step_reward
            
            # Track new samples
            new_samples_per_agent = np_env.state.samples_per_agent
            delta = new_samples_per_agent - prev_samples_per_agent
            prev_samples_per_agent = new_samples_per_agent.copy()
            
            agent_steps_new_samples += int(np.sum(delta > 0))
            env_steps_new_samples += int(np.sum(delta) > 0)
            
            # Collision counts (unique events per step)
            aa, ab = _collision_counts(base_env_jax, np_env.state)
            collisions += int(np.asarray(aa + ab).sum())

            # Distance to boundary (pixels) averaged over agents
            dist = _boundary_distance_pixels(base_env_jax, np_env.state)
            distance_sum += float(np.asarray(dist).mean())
            distance_count += 1
            
            # Store trajectory data
            if store_this_episode:
                states_seq.append(_copy_gym_state(np_env.state))
                rewards_seq.append(step_reward)
            
            dones = np.array([dones_dict[f"agent_{i}"] for i in range(num_agents)])
            if dones_dict["__all__"]:
                break
        
        # Store episode results
        mean_dist_ep = float(distance_sum / max(distance_count, 1))
        all_returns.append(episode_return)
        all_distances.append(mean_dist_ep)
        all_agent_steps_new_samples.append(agent_steps_new_samples)
        all_env_steps_new_samples.append(env_steps_new_samples)
        all_collisions.append(collisions)
        all_final_sample_counts.append(np_env.state.sample_count)
        all_total_samples_added.append(int(np_env.state.samples_per_agent.sum()))
        
        if store_this_episode and episode_data_list is not None:
            episode_data_list.append(EpisodeData(
                states=states_seq,
                rewards=rewards_seq,
                episode_return=episode_return,
                sample_count=np_env.state.sample_count,
            ))
    
    if log_every != 0:
        elapsed_s = time.perf_counter() - start_time
        rate = (num_episodes / elapsed_s) if elapsed_s > 0 else 0.0
        print(f"[plume-eval] Finished {num_episodes} episodes in {elapsed_s:.1f}s ({rate:.2f} eps/s)", flush=True)

    # Compute summary statistics
    returns_np = np.array(all_returns)
    
    summary = EvalSummary(
        num_episodes=num_episodes,
        episode_length=max_steps,
        mean_return=float(returns_np.mean()),
        std_return=float(returns_np.std()),
        mean_distance_to_boundary=float(np.mean(all_distances)),
        mean_agent_steps_new_samples=float(np.mean(all_agent_steps_new_samples)),
        mean_env_steps_new_samples=float(np.mean(all_env_steps_new_samples)),
        mean_collisions=float(np.mean(all_collisions)),
    )

    episodes = []
    for i in range(num_episodes):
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


def _copy_gym_state(state):
    """Create a copy of a GymState for trajectory storage."""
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


def generate_episode_gif(
    episode_data: EpisodeData,
    config_path: os.PathLike | str,
    out_path: os.PathLike | str,
    env_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Generate a GIF visualization from pre-computed episode data.
    
    This avoids reloading the model and re-running inference, making batch
    visualization much faster.
    """
    from jaxmarl.viz.plume_visualizer import PlumeVisualizer
    
    cfg = _load_config(config_path)
    alg = cfg.get("alg", {})
    config = {**cfg, **alg}
    config.setdefault("ENV_KWARGS", {})
    
    if env_overrides:
        config["ENV_KWARGS"] = {**config["ENV_KWARGS"], **env_overrides}
    
    # Create environment just for visualization parameters
    env, _ = env_from_config(dict(config))
    base_env = _unwrap_base_env(env)

    show_proximity_sensors = bool(getattr(base_env, "use_proximity_sensors", True))
    
    visualizer = PlumeVisualizer(
        env=base_env,
        state_seq=episode_data.states,
        reward_seq=episode_data.rewards,
        show_proximity_sensors=show_proximity_sensors,
        show_exclusion_radius=True,
        show_communication=True,
    )
    
    visualizer.animate(
        save_fname=str(out_path),
        view=False,
    )
    fig = getattr(visualizer, "_fig", None)
    if fig is not None:
        plt.close(fig)


def evaluate_checkpoint(
    *,
    model_path: os.PathLike | str,
    config_path: os.PathLike | str,
    out_dir: os.PathLike | str,
    env_overrides: Optional[Dict[str, Any]] = None,
    num_episodes: int = 16,
    seed: int = 0,
) -> Tuple[Dict[str, Any], EvalSummary]:
    """Evaluate a saved model checkpoint and write metrics + plots into out_dir."""
    out_dir = _ensure_dir(out_dir)

    cfg = _load_config(config_path)
    alg = cfg.get("alg", {})
    config = {**cfg, **alg}
    config.setdefault("ENV_KWARGS", {})
    config.setdefault("WANDB_MODE", "disabled")
    config.setdefault("WANDB_ONLINE_REPORT", False)

    if env_overrides:
        config["ENV_KWARGS"] = {**config["ENV_KWARGS"], **env_overrides}

    agent_params, agent_batch_stats = _load_checkpoint(model_path)

    env, _ = env_from_config(dict(config))
    wrapped_env = TransformersCTRolloutManager(env, batch_size=num_episodes)
    base_env = _unwrap_base_env(env)

    agent, agent_batch_stats = _init_agent(config, base_env, agent_batch_stats)

    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    obs, state = wrapped_env.batch_reset(reset_key)
    dones = {agent_name: jnp.zeros((num_episodes,), dtype=jnp.bool_) for agent_name in base_env.agents}
    dones["__all__"] = jnp.zeros((num_episodes,), dtype=jnp.bool_)

    hidden_state = ScannedTransformer.initialize_carry(
        config["AGENT_HIDDEN_DIM"], len(base_env.agents) * num_episodes, 1
    )

    episode_returns = jnp.zeros((num_episodes,), dtype=jnp.float32)
    distance_sum = jnp.zeros((num_episodes,), dtype=jnp.float32)
    distance_count = jnp.zeros((num_episodes,), dtype=jnp.int32)

    agent_steps_new_samples = jnp.zeros((num_episodes,), dtype=jnp.int32)
    env_steps_new_samples = jnp.zeros((num_episodes,), dtype=jnp.int32)

    collisions_sum = jnp.zeros((num_episodes,), dtype=jnp.int32)

    # Track sample additions via cumulative per-agent counts.
    env_state0 = getattr(state, "env_state", state)
    prev_samples_per_agent = env_state0.samples_per_agent  # (B, A)

    max_steps = int(base_env.max_steps)

    for _ in range(max_steps):
        obs_in = {a: obs[a][None, ...] for a in base_env.agents}
        dones_in = {a: dones[a][None, ...] for a in base_env.agents}

        obs_concat = jnp.concatenate([obs_in[a] for a in base_env.agents], axis=1)
        dones_concat = jnp.concatenate([dones_in[a] for a in base_env.agents], axis=1)

        hidden_state, q_vals = agent.apply(
            {"params": agent_params, "batch_stats": agent_batch_stats},
            hidden_state,
            (obs_concat, dones_concat),
            train=False,
        )

        q = q_vals[0, :, 0, :]
        actions_flat = jnp.argmax(q, axis=-1).astype(jnp.int32)
        actions_mat = actions_flat.reshape((len(base_env.agents), num_episodes))
        actions = {a: actions_mat[i] for i, a in enumerate(base_env.agents)}

        key, step_key = jax.random.split(key)
        obs, state, rewards, dones_out, _infos = wrapped_env.batch_step(step_key, state, actions)
        dones = dones_out

        episode_returns = episode_returns + rewards["__all__"]

        env_state = getattr(state, "env_state", state)
        dist = _boundary_distance_pixels(base_env, env_state).mean(axis=1)  # (B,)
        distance_sum = distance_sum + dist.astype(jnp.float32)
        distance_count = distance_count + jnp.ones((num_episodes,), dtype=jnp.int32)

        new_samples_per_agent = env_state.samples_per_agent
        delta = new_samples_per_agent - prev_samples_per_agent
        prev_samples_per_agent = new_samples_per_agent

        agent_steps_new_samples = agent_steps_new_samples + jnp.sum(delta > 0, axis=1).astype(jnp.int32)
        env_steps_new_samples = env_steps_new_samples + (jnp.sum(delta, axis=1) > 0).astype(jnp.int32)

        aa, ab = _collision_counts(base_env, env_state)
        collisions_sum = collisions_sum + aa + ab

    mean_dist = (distance_sum / jnp.maximum(distance_count, 1)).astype(jnp.float32)

    # Final scalars
    returns_np = np.array(episode_returns)
    mean_dist_np = np.array(mean_dist)
    agent_steps_np = np.array(agent_steps_new_samples)
    env_steps_np = np.array(env_steps_new_samples)
    collisions_np = np.array(collisions_sum)

    summary = EvalSummary(
        num_episodes=num_episodes,
        episode_length=max_steps,
        mean_return=float(returns_np.mean()),
        std_return=float(returns_np.std()),
        mean_distance_to_boundary=float(mean_dist_np.mean()),
        mean_agent_steps_new_samples=float(agent_steps_np.mean()),
        mean_env_steps_new_samples=float(env_steps_np.mean()),
        mean_collisions=float(collisions_np.mean()),
    )

    episodes = []
    final_sample_count = np.array(env_state.sample_count)
    total_samples_added = np.array(env_state.samples_per_agent).sum(axis=1)
    for i in range(num_episodes):
        episodes.append(
            {
                "episode_idx": i,
                "return": float(returns_np[i]),
                "mean_distance_to_boundary": float(mean_dist_np[i]),
                "agent_steps_new_samples": int(agent_steps_np[i]),
                "env_steps_new_samples": int(env_steps_np[i]),
                "collisions": int(collisions_np[i]),
                "final_sample_count": int(final_sample_count[i]),
                "total_samples_added": int(total_samples_added[i]),
            }
        )

    payload: Dict[str, Any] = {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "env_overrides": env_overrides or {},
        "summary": summary.__dict__,
        "episodes": episodes,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open(out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(episodes[0].keys()),
        )
        writer.writeheader()
        writer.writerows(episodes)

    _plot_eval(payload, out_dir / "metrics.png")
    return payload, summary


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved plume model checkpoint.")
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
        "--inference-mode",
        type=str,
        default="numpy",
        choices=["jax", "numpy"],
        help="Inference backend: 'jax' (batched JAX env) or 'numpy' (PlumeGymEnv).",
    )
    parser.add_argument(
        "--viz-out-dir",
        type=str,
        default=None,
        help="Directory to write GIF visualizations (if specified, will store trajectories)",
    )
    parser.add_argument(
        "--num-viz-episodes",
        type=int,
        default=5,
        help="Number of episodes to visualize (default: 5)",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Only generate visualizations, don't write eval metrics",
    )
    args = parser.parse_args()

    env_overrides = json.loads(args.env_overrides) if args.env_overrides else None
    
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    viz_out_dir = Path(args.viz_out_dir) if args.viz_out_dir else None
    num_trajectory_episodes = int(args.num_viz_episodes) if viz_out_dir is not None else 0
    if viz_out_dir is not None:
        _ensure_dir(viz_out_dir)

    if args.viz_only and viz_out_dir is None:
        raise SystemExit("--viz-only requires --viz-out-dir")

    if args.inference_mode == "jax":
        if viz_out_dir is not None:
            raise SystemExit("--viz-out-dir requires --inference-mode numpy")
        evaluate_checkpoint(
            model_path=args.model,
            config_path=args.config,
            out_dir=str(out_dir),
            env_overrides=env_overrides,
            num_episodes=args.num_episodes,
            seed=args.seed,
        )
        return

    payload, _summary, episode_data_list = run_episodes_batch(
        model_path=args.model,
        config_path=args.config,
        env_overrides=env_overrides,
        num_episodes=args.num_episodes,
        seed=args.seed,
        num_trajectory_episodes=num_trajectory_episodes,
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
        num_to_viz = min(args.num_viz_episodes, len(episode_data_list))
        print(f"Generating {num_to_viz} GIF visualizations...")
        for i in range(num_to_viz):
            out_path = viz_out_dir / f"episode_{i:02d}.gif"
            if args.force or not out_path.exists():
                print(f"  Generating {out_path}...")
                generate_episode_gif(
                    episode_data=episode_data_list[i],
                    config_path=args.config,
                    out_path=str(out_path),
                    env_overrides=env_overrides,
                )
            else:
                print(f"  Skipping {out_path} (exists)")


if __name__ == "__main__":
    main()
