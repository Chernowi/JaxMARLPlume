from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from plume_agent_numpy import PortablePlumeAgent
from safetensors_pure import load_file as load_safetensors


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_repo_on_syspath() -> None:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _load_meta(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _stack_obs(obs: Dict[str, np.ndarray], agent_order: list[str]) -> np.ndarray:
    # PlumeGymEnv observations are dict[str, (E,D)] per agent.
    return np.stack([obs[a] for a in agent_order], axis=0).astype(np.float32, copy=False)


def main() -> None:
    _ensure_repo_on_syspath()
    from jaxmarl.environments.plume import PlumeGymEnv

    root = _repo_root()

    ap = argparse.ArgumentParser(
        description=(
            "Validate portable plume inference by running one episode in the real Plume environment "
            "(NumPy PlumeGymEnv) using Exp03 (static+continuous) weights by default."
        )
    )
    ap.add_argument(
        "--weights",
        type=str,
        default=str(
            root
            / "models/plume_experiments/full_run/exp03_continuous/plume/transf_qmix_exp03_continuous_plume_seed0_vmap0.safetensors"
        ),
        help="Path to model .safetensors (agent + mixer ok; portable inference uses only agent,*).",
    )
    ap.add_argument(
        "--batch-stats",
        type=str,
        default=str(
            root
            / "models/plume_experiments/full_run/exp03_continuous/plume/transf_qmix_exp03_continuous_plume_seed0_vmap0_batch_stats.safetensors"
        ),
        help="Optional _batch_stats.safetensors (used if present).",
    )
    ap.add_argument(
        "--meta",
        type=str,
        default=str(Path(__file__).with_name("agent_meta.json")),
        help="Path to agent_meta.json (portable plume hyperparameters).",
    )
    ap.add_argument("--seed", type=int, default=0, help="Episode RNG seed.")
    ap.add_argument("--out", type=str, default=None, help="Optional output .npz path with trajectory + summary.")
    ap.add_argument("--verbose", action="store_true", help="Print per-step diagnostics.")

    # Defaults match Exp03's saved config (continuous static).
    ap.add_argument("--num-agents", type=int, default=4)
    ap.add_argument("--data-path", type=str, default=str(root / "episode_data/plume/env_blurred.npz"))
    ap.add_argument("--data-key", type=str, default="contamination")
    ap.add_argument("--contamination-mode", type=str, default="continuous", choices=["continuous", "binary"])
    ap.add_argument("--dynamic-mode", action="store_true", help="Enable dynamic contamination (should be off for Exp03).")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--turn-rate", type=float, default=0.45)
    ap.add_argument(
        "--turn-multipliers",
        type=float,
        nargs="+",
        default=[-1.0, -0.5, 0.0, 0.5, 1.0],
        help="Action mapping to turn-rate multipliers; must match the checkpoint action_dim.",
    )
    ap.add_argument("--exclusion-radius", type=float, default=40.0)
    ap.add_argument("--comm-radius", type=float, default=1000.0)
    ap.add_argument("--prox-d-max", type=float, default=200.0)
    ap.add_argument("--r-boundary-crossing", type=float, default=1.0)
    ap.add_argument("--collision-radius", type=float, default=10.0)
    ap.add_argument("--agent-collision-penalty", type=float, default=-0.5)
    ap.add_argument("--max-samples", type=int, default=400)
    ap.add_argument("--sample-longevity", type=float, default=1.0)
    ap.add_argument("--use-proximity-sensors", action="store_true", default=True)
    ap.add_argument("--no-proximity-sensors", action="store_false", dest="use_proximity_sensors")
    ap.add_argument("--data-loop", action="store_true", default=True)
    ap.add_argument("--no-data-loop", action="store_false", dest="data_loop")
    ap.add_argument("--binary-threshold", type=float, default=0.5)
    ap.add_argument("--boundary-threshold", type=float, default=0.5)
    ap.add_argument("--reflect-on-bounds", action="store_true", default=False)
    ap.add_argument("--spawn-at-boundary", action="store_true", default=True)
    ap.add_argument("--spawn-radius", type=float, default=60.0)

    args = ap.parse_args()

    meta = _load_meta(args.meta)
    weights = load_safetensors(args.weights)
    batch_stats: Optional[Dict[str, np.ndarray]] = None
    if args.batch_stats:
        bs_path = Path(args.batch_stats)
        if bs_path.exists():
            batch_stats = load_safetensors(bs_path)
        else:
            print(f"Warning: --batch-stats not found at {bs_path}; continuing without batch stats.")

    agent = PortablePlumeAgent.from_safetensors(weights=weights, batch_stats=batch_stats, meta=meta)

    env = PlumeGymEnv(
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        speed=args.speed,
        turn_rate=args.turn_rate,
        turn_multipliers=tuple(args.turn_multipliers),
        exclusion_radius=args.exclusion_radius,
        comm_radius=args.comm_radius,
        prox_D_max=args.prox_d_max,
        r_boundary_crossing=args.r_boundary_crossing,
        collision_radius=args.collision_radius,
        agent_collision_penalty=args.agent_collision_penalty,
        max_samples=args.max_samples,
        sample_longevity=args.sample_longevity,
        use_proximity_sensors=args.use_proximity_sensors,
        contamination_mode=args.contamination_mode,
        dynamic_mode=args.dynamic_mode,
        data_path=args.data_path,
        data_key=args.data_key,
        data_loop=args.data_loop,
        binary_threshold=args.binary_threshold,
        boundary_threshold=args.boundary_threshold,
        reflect_on_bounds=args.reflect_on_bounds,
        spawn_at_boundary=args.spawn_at_boundary,
        spawn_radius=args.spawn_radius,
    )

    obs, _ = env.reset(seed=args.seed)
    hs = agent.init_hidden(args.num_agents)

    positions = [env.state.pos.copy()]  # type: ignore[union-attr]
    headings = [env.state.heading.copy()]  # type: ignore[union-attr]
    actions_hist: list[np.ndarray] = []
    rewards_hist: list[np.ndarray] = []
    team_return = 0.0
    agent_returns = np.zeros((args.num_agents,), dtype=np.float32)

    done_all = False
    t = 0
    while not done_all:
        obs_arr = _stack_obs(obs, env.agents)
        hs, q = agent(hs=hs, obs=obs_arr, resets=None)
        actions = np.argmax(q, axis=-1).astype(np.int32)

        action_dict = {name: int(actions[i]) for i, name in enumerate(env.agents)}
        obs, rewards_dict, dones, info = env.step(action_dict)

        r = np.array([rewards_dict[name] for name in env.agents], dtype=np.float32)
        team_r = float(r.sum())
        team_return += team_r
        agent_returns += r

        actions_hist.append(actions)
        rewards_hist.append(r)
        positions.append(env.state.pos.copy())  # type: ignore[union-attr]
        headings.append(env.state.heading.copy())  # type: ignore[union-attr]

        done_all = bool(dones.get("__all__", False))
        if args.verbose:
            sample_count = info.get("sample_count")
            sample_count_v = float(sample_count[0]) if isinstance(sample_count, np.ndarray) else None
            print(f"t={t:03d} team_r={team_r:+.3f} team_return={team_return:+.3f} sample_count={sample_count_v}")
        t += 1

    summary = {
        "seed": int(args.seed),
        "steps": int(t),
        "team_return": float(team_return),
        "agent_returns": agent_returns.astype(np.float32),
        "final_sample_count": int(getattr(env.state, "sample_count", -1)),  # type: ignore[union-attr]
        "samples_per_agent": getattr(env.state, "samples_per_agent", None),  # type: ignore[union-attr]
    }

    print(f"Episode finished: steps={summary['steps']} team_return={summary['team_return']:.3f}")
    print(f"Per-agent returns: {summary['agent_returns'].tolist()}")
    print(f"Final sample_count: {summary['final_sample_count']}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            positions=np.stack(positions, axis=0).astype(np.float32),
            headings=np.stack(headings, axis=0).astype(np.float32),
            actions=np.stack(actions_hist, axis=0).astype(np.int32),
            rewards=np.stack(rewards_hist, axis=0).astype(np.float32),
            team_return=np.array(summary["team_return"], dtype=np.float32),
            agent_returns=summary["agent_returns"],
            final_sample_count=np.array(summary["final_sample_count"], dtype=np.int32),
            samples_per_agent=np.asarray(summary["samples_per_agent"]) if summary["samples_per_agent"] is not None else np.array([]),
            config=json.dumps(vars(args), sort_keys=True),
        )
        print(f"Wrote trajectory: {out_path}")


if __name__ == "__main__":
    main()

