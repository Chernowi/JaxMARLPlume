from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from omegaconf import OmegaConf
except ModuleNotFoundError:  # pragma: no cover
    OmegaConf = None  # type: ignore[assignment]


BASE_MAIN_CONFIG_PATH = Path("baselines/QLearning/config/config.yaml")
BASE_ALG_CONFIG_PATH = Path("baselines/QLearning/config/alg/transf_qmix_plume.yaml")


DEFAULT_DYNAMIC_DATA_DIR = Path("episode_data/dynamic_plume/dynamic_simulations")
DEFAULT_DYNAMIC_MULTI_SOURCE_DATA_DIR = Path("episode_data/dynamic_plume/dynamic_multi_source_simulations")
DEFAULT_STATIC_DATA_PATH = Path("episode_data/plume/env_blurred.npz")


COMM_RADIUS_SHORT = 250
COMM_RADIUS_MEDIUM = 500
# NOTE: The base model uses the default comm radius from
# `baselines/QLearning/config/alg/transf_qmix_plume.yaml` (1000).
COMM_RADIUS_LONG = 2000


COMM_LOSS_SMALL = 0.1
COMM_LOSS_MEDIUM = 0.3
COMM_LOSS_LARGE = 0.5


NOISE_SMALL = {"sensor_noise_scale": 0.05, "location_noise_scale": 10.0}
NOISE_MEDIUM = {"sensor_noise_scale": 0.10, "location_noise_scale": 25.0}
NOISE_LARGE = {"sensor_noise_scale": 0.20, "location_noise_scale": 50.0}

# Shared env parameters for *dynamic* plume experiments.
# Keep these centralized so training + cross-evaluation stays consistent.
DYNAMIC_ENV_COMMON_OVERRIDES = {
    "speed": 4.0,
    "exclusion_radius": 10,
    "prox_D_max": 12,
}

RANDOM_SPAWN_OVERRIDES = {
    "spawn_completely_random": True,
    # Be explicit (base config uses boundary spawns).
    "spawn_at_boundary": False,
    "spawn_outside_facing_boundary": False,
}


@dataclass(frozen=True)
class ModelSpec:
    exp_id: str
    alg_name: str
    env_overrides: Dict[str, Any]
    alg_overrides: Dict[str, Any] = field(default_factory=dict)
    total_timesteps: int = 40_000_000
    seed: int = 0
    num_seeds: int = 1
    notes: Optional[str] = None
    init_model_path: Optional[str] = None
    init_batch_stats_path: Optional[str] = None
    init_timesteps: Optional[int] = None
    init_updates: Optional[int] = None
    init_train_state_step: Optional[int] = None


def load_base_train_config() -> Dict[str, Any]:
    """Hydra-like config dict consumed by `baselines/QLearning/transf_qmix.py:single_run`."""
    if OmegaConf is not None:
        base = OmegaConf.load(str(BASE_MAIN_CONFIG_PATH))
        alg = OmegaConf.load(str(BASE_ALG_CONFIG_PATH))
        cfg = OmegaConf.to_container(base, resolve=True)  # type: ignore[assignment]
        cfg["alg"] = OmegaConf.to_container(alg, resolve=True)  # type: ignore[index]
        return cfg  # type: ignore[return-value]

    # Fallback: parse the YAML configs without OmegaConf.
    # This keeps training usable in lightweight environments (no Hydra/OmegaConf),
    # as long as the training entrypoint accepts a plain dict config.
    import yaml

    base = yaml.safe_load(BASE_MAIN_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    alg = yaml.safe_load(BASE_ALG_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(base, dict) or not isinstance(alg, dict):
        raise TypeError("Expected YAML configs to parse into dicts.")
    base["alg"] = alg
    return base


def default_model_specs(run_name: str = "full_run") -> Dict[str, ModelSpec]:
    base_ckpt_dir = Path("models/plume_experiments") / run_name / "exp03_continuous" / "plume"
    base_model_path = base_ckpt_dir / "transf_qmix_exp03_continuous_plume_seed0_vmap0.safetensors"
    base_batch_stats_path = base_ckpt_dir / "transf_qmix_exp03_continuous_plume_seed0_vmap0_batch_stats.safetensors"
    return {
        # 2) Binary contamination
        "exp02_binary": ModelSpec(
            exp_id="exp02_binary",
            alg_name="transf_qmix_exp02_binary",
            env_overrides={"contamination_mode": "binary"},
        ),
        # 3) Continuous contamination (base)
        "exp03_continuous": ModelSpec(
            exp_id="exp03_continuous",
            alg_name="transf_qmix_exp03_continuous",
            env_overrides={"contamination_mode": "continuous"},
        ),
        # 5) No proximity sensors
        "exp05_no_prox": ModelSpec(
            exp_id="exp05_no_prox",
            alg_name="transf_qmix_exp05_no_prox",
            env_overrides={"use_proximity_sensors": False},
        ),
        # 6) Dynamic contamination (multiple pre-generated episodes)
        "exp06_dynamic": ModelSpec(
            exp_id="exp06_dynamic",
            alg_name="transf_qmix_exp06_dynamic",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            }
        ),
        # 18) Dynamic contamination (multiple sources per episode)
        "exp18_dynamic_multi_source": ModelSpec(
            exp_id="exp18_dynamic_multi_source",
            alg_name="transf_qmix_exp18_dynamic_multi_source",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_MULTI_SOURCE_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            }
        ),
        # 10) Dynamic longevity sweep
        "exp10_dynamic_longevity_short": ModelSpec(
            exp_id="exp10_dynamic_longevity_short",
            alg_name="transf_qmix_exp10_dynamic_longevity_short",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                "sample_longevity": 0.2,
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            }
        ),
        "exp10_dynamic_longevity_medium": ModelSpec(
            exp_id="exp10_dynamic_longevity_medium",
            alg_name="transf_qmix_exp10_dynamic_longevity_medium",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                "sample_longevity": 0.4,
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            }
        ),
        "exp10_dynamic_longevity_long": ModelSpec(
            exp_id="exp10_dynamic_longevity_long",
            alg_name="transf_qmix_exp10_dynamic_longevity_long",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                "sample_longevity": 0.6,
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            }
        ),
        # 13) Communication radius sweep
        "exp13_comm_short": ModelSpec(
            exp_id="exp13_comm_short",
            alg_name="transf_qmix_exp13_comm_short",
            env_overrides={"comm_radius": COMM_RADIUS_SHORT},
        ),
        "exp13_comm_medium": ModelSpec(
            exp_id="exp13_comm_medium",
            alg_name="transf_qmix_exp13_comm_medium",
            env_overrides={"comm_radius": COMM_RADIUS_MEDIUM},
        ),
        "exp13_comm_long": ModelSpec(
            exp_id="exp13_comm_long_2000",
            alg_name="transf_qmix_exp13_comm_long_2000",
            env_overrides={"comm_radius": COMM_RADIUS_LONG},
        ),
        # 15) Noise-trained model (medium)
        "exp15_noise_trained_medium": ModelSpec(
            exp_id="exp15_noise_trained_medium",
            alg_name="transf_qmix_exp15_noise_trained_medium",
            env_overrides={
                "enable_sensor_noise": True,
                "sensor_noise_type": "gaussian",
                "sensor_noise_clip": True,
                "enable_location_noise": True,
                "location_noise_type": "gaussian",
                "location_noise_clip": True,
                **NOISE_MEDIUM,
            },
            total_timesteps=60_000_000,
        ),
        # 16) Communication-loss-trained model (medium)
        "exp16_comm_loss_trained_medium": ModelSpec(
            exp_id="exp16_comm_loss_trained_medium",
            alg_name="transf_qmix_exp16_comm_loss_trained_medium",
            env_overrides={"comm_loss_prob": COMM_LOSS_MEDIUM},
            total_timesteps=60_000_000,
        ),
        # 19) Do agents learn when spawned in random positions?
        "exp19_static_random_spawn": ModelSpec(
            exp_id="exp19_static_random_spawn",
            alg_name="transf_qmix_exp19_static_random_spawn",
            env_overrides={**RANDOM_SPAWN_OVERRIDES},
            alg_overrides={"EPSILON_ANNEAL_TIME": 1_000_000},
            total_timesteps=60_000_000,
        ),
        "exp19_dynamic_random_spawn": ModelSpec(
            exp_id="exp19_dynamic_random_spawn",
            alg_name="transf_qmix_exp19_dynamic_random_spawn",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
                **RANDOM_SPAWN_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 1_000_000},
            total_timesteps=60_000_000,
        ),
        "exp19_dynamic_multi_source_random_spawn": ModelSpec(
            exp_id="exp19_dynamic_multi_source_random_spawn",
            alg_name="transf_qmix_exp19_dynamic_multi_source_random_spawn",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_MULTI_SOURCE_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
                **RANDOM_SPAWN_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 1_000_000},
            total_timesteps=60_000_000,
        ),
        # 20-22) Final long training runs (150M steps)
        "exp20_final_static_150m": ModelSpec(
            exp_id="exp20_final_static_150m",
            alg_name="transf_qmix_exp20_final_static_150m",
            env_overrides={"max_steps": 200},
            alg_overrides={
                "NUM_STEPS": 200,
                "EPSILON_ANNEAL_TIME": 2_500_000,
            },
            total_timesteps=150_000_000,
        ),
        "exp21_final_dynamic_150m": ModelSpec(
            exp_id="exp21_final_dynamic_150m",
            alg_name="transf_qmix_exp21_final_dynamic_150m",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 2_500_000},
            total_timesteps=150_000_000,
        ),
        "exp22_final_dynamic_multi_source_150m": ModelSpec(
            exp_id="exp22_final_dynamic_multi_source_150m",
            alg_name="transf_qmix_exp22_final_dynamic_multi_source_150m",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_MULTI_SOURCE_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 2_500_000},
            total_timesteps=150_000_000,
        ),
        # 23-25) Final long training runs (150M steps) with random spawning
        "exp23_final_static_random_spawn_150m": ModelSpec(
            exp_id="exp23_final_static_random_spawn_150m",
            alg_name="transf_qmix_exp23_final_static_random_spawn_150m",
            env_overrides={"max_steps": 200, **RANDOM_SPAWN_OVERRIDES},
            alg_overrides={
                "NUM_STEPS": 200,
                "EPSILON_ANNEAL_TIME": 2_500_000,
            },
            total_timesteps=150_000_000,
        ),
        "exp24_final_dynamic_random_spawn_150m": ModelSpec(
            exp_id="exp24_final_dynamic_random_spawn_150m",
            alg_name="transf_qmix_exp24_final_dynamic_random_spawn_150m",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
                **RANDOM_SPAWN_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 2_500_000},
            total_timesteps=150_000_000,
        ),
        "exp25_final_dynamic_multi_source_random_spawn_150m": ModelSpec(
            exp_id="exp25_final_dynamic_multi_source_random_spawn_150m",
            alg_name="transf_qmix_exp25_final_dynamic_multi_source_random_spawn_150m",
            env_overrides={
                "dynamic_mode": True,
                "data_path": str(DEFAULT_DYNAMIC_MULTI_SOURCE_DATA_DIR),
                "data_key": "contamination",
                **DYNAMIC_ENV_COMMON_OVERRIDES,
                **RANDOM_SPAWN_OVERRIDES,
            },
            alg_overrides={"EPSILON_ANNEAL_TIME": 2_500_000},
            total_timesteps=150_000_000,
        ),
    }
