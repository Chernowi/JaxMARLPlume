"""
JAX-based Plume Environment for Multi-Agent Contamination Mapping.
Adapted from the original NumPy-based implementation to use JAX for jittable operations.
"""

import jax
import jax.numpy as jnp
from jax import lax
import chex
from flax import struct
from typing import Tuple, Dict, Optional, List
from functools import partial
import os
import glob
import numpy as np

from jaxmarl.environments.multi_agent_env import MultiAgentEnv, State
from jaxmarl.environments import spaces


def _load_npz_array(path: str, data_key: str) -> np.ndarray:
    with np.load(path) as data:
        if data_key in data:
            arr = data[data_key]
        elif len(data.files) == 1:
            fallback_key = data.files[0]
            print(
                f"Warning: data_key '{data_key}' not found in {path}; using '{fallback_key}' instead."
            )
            arr = data[fallback_key]
        else:
            raise KeyError(f"Key '{data_key}' not found in {path}. Available keys: {data.files}")
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Contamination data must be 2D or 3D. Got shape {arr.shape} in {path}.")
    return arr.astype(np.float32)


def load_contamination_data(path: str, data_key: str) -> Tuple[chex.Array, chex.Array, List[str]]:
    """Load contamination data from a .npz file or a directory of .npz files.

    Returns:
        Tuple of (data, lengths, files) where:
        - data: JAX array of shape (N, T_max, H, W)
        - lengths: JAX array of shape (N,) with actual time lengths
        - files: List of file paths corresponding to each simulation
    """
    if path is None:
        raise ValueError("data_path must be provided.")

    if not os.path.exists(path):
        alt_path = os.path.join(os.getcwd(), path)
        if os.path.exists(alt_path):
            path = alt_path

    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.npz")))
        if not files:
            raise FileNotFoundError(f"No .npz files found in data_path directory: {path}")
        arrays = []
        lengths = []
        height = width = None
        for fpath in files:
            arr = _load_npz_array(fpath, data_key)
            if height is None:
                _, height, width = arr.shape
            else:
                if arr.shape[1] != height or arr.shape[2] != width:
                    raise ValueError(
                        "All contamination data files must share spatial dimensions. "
                        f"Expected ({height}, {width}), got ({arr.shape[1]}, {arr.shape[2]}) in {fpath}."
                    )
            arrays.append(arr)
            lengths.append(arr.shape[0])

        max_t = max(lengths)
        data = np.zeros((len(files), max_t, height, width), dtype=np.float32)
        for idx, arr in enumerate(arrays):
            data[idx, : arr.shape[0]] = arr
        return jnp.array(data), jnp.array(lengths, dtype=jnp.int32), files

    if not os.path.exists(path):
        raise FileNotFoundError(f"Contamination data file not found: {path}")

    arr = _load_npz_array(path, data_key)
    data = arr[None, ...]
    lengths = jnp.array([arr.shape[0]], dtype=jnp.int32)
    return jnp.array(data), lengths, [path]


@struct.dataclass
class EnvState(State):
    """State of the Plume environment."""
    # Agent states
    pos: chex.Array  # (n_agents, 2) - agent positions
    heading: chex.Array  # (n_agents,) - agent headings in radians
    
    # Contamination tracking
    prev_contam_state: chex.Array  # (n_agents,) - previous contamination state
    contam_time_counter: chex.Array  # (n_agents,) - time spent in current area
    contam_noise: chex.Array  # (n_agents,) - sensor noise applied to contamination feature

    # Observation noise / communication loss (applied only to observations, not dynamics)
    pos_noise: chex.Array  # (n_agents, 2) - noise applied to position observations (pixels)
    heading_noise: chex.Array  # (n_agents,) - noise applied to heading observations (radians)
    comm_mask: chex.Array  # (n_agents, n_agents) - communication availability mask
    
    # Confirmed samples (boundary crossings)
    samples: chex.Array  # (max_samples, 3) - [x, y, label] for each sample
    sample_times: chex.Array  # (max_samples,) - timestep when each sample was recorded
    sample_known: chex.Array  # (max_samples, n_agents) - whether each agent knows each sample
    sample_count: int  # Number of active samples
    sample_write_idx: int  # Ring buffer index for sample updates when aging
    samples_per_agent: chex.Array  # (n_agents,) - samples collected by each agent
    
    # Episode tracking
    step: int  # Current timestep
    done: chex.Array  # Episode done flag

    # Data file selection
    data_file_idx: int  # Which contamination data file is active
    
    # Previous positions for crossing detection
    prev_pos: chex.Array  # (n_agents, 2) - positions from previous step
    init_pos: chex.Array  # (n_agents, 2) - positions at episode start


class Plume(MultiAgentEnv):
    """
    JAX-based Plume Environment for Multi-Agent Contamination Boundary Detection.

    Agents navigate a 2D domain to detect and sample boundaries between contaminated
    and uncontaminated regions. The environment supports:
    - Binary or continuous contamination sensing
    - Entity-based observations for transformer architectures
    - Boundary crossing rewards with spatial exclusion
    """
    
    def __init__(
        self,
        num_agents: int = 4,
        map_width: int = 800,
        map_height: int = 600,
        max_steps: int = 400,
        speed: float = 3.0,
        turn_rate: float = 0.45,
        turn_multipliers: Tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0),
        exclusion_radius: float = 30.0,
        comm_radius: float = 25.0,
        prox_D_max: float = 60.0,
        r_boundary_crossing: float = 1.0,
        collision_radius: float = 10.0,
        agent_collision_penalty: float = -0.1,
        max_samples: int = 1000,
        sample_longevity: float = 1.0,
        use_proximity_sensors: bool = True,
        others_all: bool = False,
        contamination_mode: str = "continuous",
        dynamic_mode: bool = False,
        data_path: Optional[str] = "episode_data/plume/env_blurred.npz",
        data_key: str = "contamination",
        data_loop: bool = True,
        binary_threshold: float = 0.5,
        boundary_threshold: float = 0.5,
        enable_sensor_noise: bool = False,
        sensor_noise_type: str = "gaussian",
        sensor_noise_scale: float = 0.05,
        sensor_noise_clip: bool = True,
        enable_location_noise: bool = False,
        location_noise_type: str = "gaussian",
        location_noise_scale: float = 0.0,
        location_noise_clip: bool = True,
        enable_heading_noise: bool = False,
        heading_noise_type: str = "gaussian",
        heading_noise_scale: float = 0.0,
        heading_noise_wrap: bool = True,
        comm_loss_prob: float = 0.0,
        reflect_on_bounds: bool = True,
        spawn_completely_random: bool = False,
        spawn_at_boundary: bool = False,
        spawn_outside_facing_boundary: bool = False,
        spawn_distance_from_boundary: float = 50.0,
        spawn_radius: float = 50.0,
        custom_spawn_location: bool = False,
        spawn_center_x: float = 0.0,
        spawn_center_y: float = 0.0,
        **kwargs
    ):
        """
        Initialize the Plume environment.

        Args:
            num_agents: Number of agents
            map_width: Width of the environment in pixels
            map_height: Height of the environment in pixels
            max_steps: Maximum episode length
            speed: Agent forward velocity (pixels/step)
            turn_rate: Maximum angular velocity (radians/step)
            turn_multipliers: Action mapping to angular velocities
            exclusion_radius: Minimum distance between samples
            comm_radius: Agent communication range
            prox_D_max: Maximum proximity sensor range
            r_boundary_crossing: Reward for boundary crossing
            collision_radius: Collision detection radius
            agent_collision_penalty: Penalty for agent-agent collision
            max_samples: Maximum number of boundary samples to track
            sample_longevity: Fraction of episode to keep samples active
            use_proximity_sensors: Include proximity sensors in observations
            others_all: Observe all agents regardless of comm range
            contamination_mode: "continuous" or "binary"
            dynamic_mode: Enable time-varying contamination (or infer from data)
            data_path: Path to contamination .npz file or directory
            data_key: Key for contamination data inside the .npz file
            data_loop: Loop data when episode exceeds length
            binary_threshold: Threshold for binary contamination state
            boundary_threshold: Threshold for boundary crossings
            enable_sensor_noise: Inject sensor noise into contamination feature
            sensor_noise_type: "gaussian" or "uniform"
            sensor_noise_scale: Noise scale for sensor noise
            sensor_noise_clip: Clip noisy contamination to [0, 1]
            enable_location_noise: Inject observation noise into agent positions (affects rel_x/rel_y features)
            location_noise_type: "gaussian" or "uniform"
            location_noise_scale: Position noise scale (pixels)
            location_noise_clip: Clip noisy positions to map bounds before computing observation features
            enable_heading_noise: Inject observation noise into headings (affects sin/cos features)
            heading_noise_type: "gaussian" or "uniform"
            heading_noise_scale: Heading noise scale (radians)
            heading_noise_wrap: Wrap noisy headings to [-pi, pi]
            comm_loss_prob: Probability of communication link loss per step (agent-agent visibility)
            reflect_on_bounds: Reflect agents on boundaries
            spawn_completely_random: Spawn agents uniformly at random
            spawn_at_boundary: Spawn agents near the contamination boundary
            spawn_outside_facing_boundary: Spawn in clean area and face boundary
            spawn_distance_from_boundary: Offset distance for boundary-facing spawns
            spawn_radius: Radius around spawn center
            custom_spawn_location: Use custom spawn center coordinates
            spawn_center_x: Custom spawn center x coordinate
            spawn_center_y: Custom spawn center y coordinate
        """
        super().__init__(num_agents=num_agents)

        removed_kwargs = {
            "enable_boats",
            "max_boats",
            "boat_spawn_probability",
            "boat_speed",
            "boat_random_crossing",
            "boat_min_distance_from_boundary",
            "boat_collision_penalty",
            "direct_angle_control",
            "sample_dedup_eps",
        }
        unexpected_removed = removed_kwargs.intersection(kwargs.keys())
        if unexpected_removed:
            raise ValueError(
                "Plume no longer supports boats, direct-angle control, or sample deduplication. "
                f"Remove these kwargs: {sorted(unexpected_removed)}"
            )
        
        # Environment parameters
        self.num_agents = num_agents
        self.map_width = map_width
        self.map_height = map_height
        self.max_steps = max_steps
        self.speed = speed
        self.crossing_samples_max = max(2, int(np.ceil(2.0 * self.speed)) + 1)
        self.turn_rate = turn_rate
        self.turn_multipliers = jnp.array(turn_multipliers, dtype=jnp.float32)
        self.num_actions = len(turn_multipliers)
        self._max_travel_distance = float(max(self.speed * self.max_steps, 1e-6))

        # Boundary and collision parameters
        self.exclusion_radius = exclusion_radius
        self.comm_radius = comm_radius
        self.prox_D_max = prox_D_max
        self.r_boundary_crossing = r_boundary_crossing
        self.collision_radius = collision_radius
        self.agent_collision_penalty = agent_collision_penalty

        # Observation parameters
        self.max_samples = max_samples
        self.sample_longevity = sample_longevity
        self.use_proximity_sensors = use_proximity_sensors
        self.others_all = others_all
        mode = contamination_mode.strip().lower()
        if mode not in ("continuous", "binary"):
            raise ValueError(
                f"contamination_mode must be 'continuous' or 'binary'. Got '{contamination_mode}'."
            )
        self.contamination_mode = mode
        self.continuous_mode = mode == "continuous"
        self.binary_mode = mode == "binary"
        self.dynamic_mode = bool(dynamic_mode)
        self.data_loop = data_loop
        self.binary_threshold = float(binary_threshold)
        self.boundary_threshold = float(boundary_threshold)
        self.enable_sensor_noise = enable_sensor_noise
        self.sensor_noise_type = sensor_noise_type
        self.sensor_noise_scale = sensor_noise_scale
        self.sensor_noise_clip = sensor_noise_clip
        self.enable_location_noise = bool(enable_location_noise)
        self.location_noise_type = location_noise_type
        self.location_noise_scale = float(location_noise_scale)
        self.location_noise_clip = bool(location_noise_clip)
        self.enable_heading_noise = bool(enable_heading_noise)
        self.heading_noise_type = heading_noise_type
        self.heading_noise_scale = float(heading_noise_scale)
        self.heading_noise_wrap = bool(heading_noise_wrap)
        self.comm_loss_prob = float(comm_loss_prob)
        self.reflect_on_bounds = reflect_on_bounds

        if not (0.0 <= self.comm_loss_prob <= 1.0):
            raise ValueError(f"comm_loss_prob must be in [0, 1]. Got {self.comm_loss_prob}.")
        if self.location_noise_scale < 0.0:
            raise ValueError(
                f"location_noise_scale must be non-negative. Got {self.location_noise_scale}."
            )
        if self.heading_noise_scale < 0.0:
            raise ValueError(f"heading_noise_scale must be non-negative. Got {self.heading_noise_scale}.")

        # Sample longevity configuration
        if self.sample_longevity >= 1.0:
            self.sample_max_age = max_steps
            self.use_sample_aging = False
        else:
            self.sample_max_age = max(1, int(round(self.sample_longevity * max_steps)))
            self.use_sample_aging = True

        # Spawn parameters
        self.spawn_completely_random = spawn_completely_random
        self.spawn_at_boundary = spawn_at_boundary
        self.spawn_outside_facing_boundary = spawn_outside_facing_boundary
        self.spawn_distance_from_boundary = spawn_distance_from_boundary
        self.spawn_radius = spawn_radius
        self.custom_spawn_location = custom_spawn_location
        self.spawn_center_x = spawn_center_x
        self.spawn_center_y = spawn_center_y

        # Load contamination data from .npz files (static or dynamic)
        if data_path is None:
            raise ValueError("data_path must be provided (synthetic fallback removed).")
        self.contamination_data, self.data_lengths, self.data_files = load_contamination_data(
            data_path, data_key
        )
        self.data_num_files = int(self.contamination_data.shape[0])
        self.data_t_max = int(self.contamination_data.shape[1])
        self.dynamic_mode = bool(self.dynamic_mode or self.data_t_max > 1)

        loaded_height = int(self.contamination_data.shape[2])
        loaded_width = int(self.contamination_data.shape[3])
        if loaded_height != map_height or loaded_width != map_width:
            print(
                f"Warning: Loaded data dimensions ({loaded_width}x{loaded_height}) "
                f"differ from specified dimensions ({map_width}x{map_height}). "
                "Using data dimensions."
            )
        self.map_width = loaded_width
        self.map_height = loaded_height
        # Use first frame as a static reference map for visualization/spawn heuristics
        self.contamination_map = self.contamination_data[0, 0]

        # Precompute boundary pixels for spawn heuristics (avoid slow JIT constant folding).
        # When data_path is a directory, boundaries are precomputed per episode so that
        # spawn-at-boundary uses the boundary of the sampled data_file_idx.
        need_boundary = self.spawn_at_boundary or self.spawn_outside_facing_boundary
        if need_boundary:
            (
                self._boundary_x_all,
                self._boundary_y_all,
                self._boundary_num_valid,
                self._boundary_nx_all,
                self._boundary_ny_all,
            ) = self._precompute_boundaries_all(with_normals=self.spawn_outside_facing_boundary)
        else:
            self._boundary_x_all = None
            self._boundary_y_all = None
            self._boundary_num_valid = None
            self._boundary_nx_all = None
            self._boundary_ny_all = None
        
        # Entity feature dimensions
        # Features: [rel_x, rel_y, sin(heading), cos(heading), contam_feature] + proximity(8) + is_self(1)
        self.entity_feat_dim = 5 + (8 if self.use_proximity_sensors else 0) + 1
        
        # Agent names
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]
        
        # Define action and observation spaces
        self.action_spaces = {agent: spaces.Discrete(self.num_actions) for agent in self.agents}
        
        # Observation space is entity-based (variable number of entities)
        # Each entity has entity_feat_dim features
        n_entities = self.num_agents
        self.observation_spaces = {
            agent: spaces.Box(
                low=-jnp.inf,
                high=jnp.inf,
                shape=(n_entities, self.entity_feat_dim),
                dtype=jnp.float32
            )
            for agent in self.agents
        }
    
    def _compute_boundary_pixels_np(
        self, contam_map: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Compute boundary pixel coordinates from a single contamination frame (NumPy)."""
        contam = np.asarray(contam_map, dtype=np.float32)
        threshold = self.boundary_threshold if self.continuous_mode else self.binary_threshold
        mask = (contam >= threshold).astype(np.float32)

        grad_x = np.abs(np.diff(mask, axis=1, append=mask[:, -1:]))
        grad_y = np.abs(np.diff(mask, axis=0, append=mask[-1:, :]))
        boundary_mask = (grad_x + grad_y) > 0.5
        boundary_indices = np.argwhere(boundary_mask)

        if len(boundary_indices) == 0:
            boundary_x = np.array([self.map_width / 2], dtype=np.float32)
            boundary_y = np.array([self.map_height / 2], dtype=np.float32)
            return boundary_x, boundary_y, 1

        boundary_y = boundary_indices[:, 0].astype(np.float32)
        boundary_x = boundary_indices[:, 1].astype(np.float32)
        num_valid = int(boundary_indices.shape[0])

        max_boundary_points = 50000
        if num_valid > max_boundary_points:
            indices = np.linspace(0, num_valid - 1, max_boundary_points, dtype=np.int32)
            boundary_x = boundary_x[indices]
            boundary_y = boundary_y[indices]
            num_valid = max_boundary_points

        return boundary_x, boundary_y, num_valid

    def _compute_boundary_normals_np(
        self, contam_map: np.ndarray, boundary_x: np.ndarray, boundary_y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute boundary normals from a single contamination frame (NumPy)."""
        contam = np.asarray(contam_map, dtype=np.float32)
        grad_y, grad_x = np.gradient(contam)
        bx = boundary_x.astype(np.int32)
        by = boundary_y.astype(np.int32)
        gx = grad_x[by, bx]
        gy = grad_y[by, bx]
        norm = np.sqrt(gx**2 + gy**2) + 1e-6
        return (gx / norm).astype(np.float32), (gy / norm).astype(np.float32)

    def _precompute_boundaries_all(
        self, *, with_normals: bool
    ) -> Tuple[chex.Array, chex.Array, chex.Array, Optional[chex.Array], Optional[chex.Array]]:
        """Precompute per-episode boundary pixels (and optionally normals) at init time."""
        bx_list: List[np.ndarray] = []
        by_list: List[np.ndarray] = []
        n_list: List[int] = []
        nx_list: List[np.ndarray] = []
        ny_list: List[np.ndarray] = []

        max_points = 0
        for file_idx in range(self.data_num_files):
            frame0 = np.array(self.contamination_data[file_idx, 0], dtype=np.float32)
            bx, by, n = self._compute_boundary_pixels_np(frame0)
            bx_list.append(bx)
            by_list.append(by)
            n_list.append(n)
            max_points = max(max_points, n)

            if with_normals:
                nx, ny = self._compute_boundary_normals_np(frame0, bx, by)
                nx_list.append(nx)
                ny_list.append(ny)

        bx_all = np.zeros((self.data_num_files, max_points), dtype=np.float32)
        by_all = np.zeros((self.data_num_files, max_points), dtype=np.float32)
        for i in range(self.data_num_files):
            n = int(n_list[i])
            bx_all[i, :n] = bx_list[i][:n]
            by_all[i, :n] = by_list[i][:n]

        num_valid = np.asarray(n_list, dtype=np.int32)

        nx_all = ny_all = None
        if with_normals:
            nx_all_np = np.zeros((self.data_num_files, max_points), dtype=np.float32)
            ny_all_np = np.zeros((self.data_num_files, max_points), dtype=np.float32)
            for i in range(self.data_num_files):
                n = int(n_list[i])
                nx_all_np[i, :n] = nx_list[i][:n]
                ny_all_np[i, :n] = ny_list[i][:n]
            nx_all = jnp.array(nx_all_np, dtype=jnp.float32)
            ny_all = jnp.array(ny_all_np, dtype=jnp.float32)

        return (
            jnp.array(bx_all, dtype=jnp.float32),
            jnp.array(by_all, dtype=jnp.float32),
            jnp.array(num_valid, dtype=jnp.int32),
            nx_all,
            ny_all,
        )

    def _spawn_around_center(self, key: chex.PRNGKey, center: chex.Array) -> chex.Array:
        """Spawn all agents around a center point within spawn_radius."""
        offsets = jax.random.uniform(
            key,
            (self.num_agents, 2),
            minval=-self.spawn_radius,
            maxval=self.spawn_radius,
        )
        pos = center + offsets
        return jnp.clip(
            pos,
            jnp.array([0.0, 0.0]),
            jnp.array([self.map_width - 1, self.map_height - 1]),
        )

    def _spawn_at_boundary(self, key: chex.PRNGKey, data_file_idx: chex.Array) -> chex.Array:
        """Spawn agents near the contamination boundary for the selected episode.

        Matches the original algae behavior: each agent spawns around an independently
        sampled boundary pixel (no shared center), which avoids early clustering that
        can be penalized by exclusion logic.
        """
        boundary_x = self._boundary_x_all[data_file_idx]
        boundary_y = self._boundary_y_all[data_file_idx]
        num_valid = self._boundary_num_valid[data_file_idx]
        key_idx, key_offsets = jax.random.split(key, 2)

        idx = jax.random.randint(key_idx, (self.num_agents,), 0, num_valid)
        centers = jnp.stack([boundary_x[idx], boundary_y[idx]], axis=1)

        offsets = jax.random.uniform(
            key_offsets,
            (self.num_agents, 2),
            minval=-self.spawn_radius,
            maxval=self.spawn_radius,
        )
        pos = centers + offsets
        return jnp.clip(
            pos,
            jnp.array([0.0, 0.0]),
            jnp.array([self.map_width - 1, self.map_height - 1]),
        )

    def _spawn_outside_facing_boundary(
        self, key: chex.PRNGKey, data_file_idx: chex.Array
    ) -> Tuple[chex.Array, chex.Array]:
        """Spawn in clean area and face towards the boundary for the selected episode."""
        key_center, key_offsets, key_dir = jax.random.split(key, 3)

        boundary_x = self._boundary_x_all[data_file_idx]
        boundary_y = self._boundary_y_all[data_file_idx]
        num_valid = self._boundary_num_valid[data_file_idx]
        idx = jax.random.randint(key_center, (), 0, num_valid)
        center = jnp.array([boundary_x[idx], boundary_y[idx]])

        if self._boundary_nx_all is not None and self._boundary_ny_all is not None:
            nx = self._boundary_nx_all[data_file_idx]
            ny = self._boundary_ny_all[data_file_idx]
            normal = jnp.array([nx[idx], ny[idx]])
        else:
            normal = jnp.zeros((2,), dtype=jnp.float32)

        norm = jnp.linalg.norm(normal)
        rand_angle = jax.random.uniform(key_dir, minval=-jnp.pi, maxval=jnp.pi)
        rand_dir = jnp.array([jnp.cos(rand_angle), jnp.sin(rand_angle)])
        direction = jnp.where(norm > 1e-3, normal / norm, rand_dir)

        spawn_center = center - direction * self.spawn_distance_from_boundary
        spawn_center = jnp.clip(
            spawn_center,
            jnp.array([0.0, 0.0]),
            jnp.array([self.map_width - 1, self.map_height - 1]),
        )
        positions = self._spawn_around_center(key_offsets, spawn_center)
        heading = jnp.arctan2(direction[1], direction[0])
        headings = jnp.full((self.num_agents,), heading)
        return positions, headings

    def _spawn_random_positions(self, key: chex.PRNGKey) -> chex.Array:
        return jax.random.uniform(
            key,
            shape=(self.num_agents, 2),
            minval=jnp.array([0.0, 0.0]),
            maxval=jnp.array([self.map_width - 1, self.map_height - 1]),
        )

    def _sample_random_headings(self, key: chex.PRNGKey) -> chex.Array:
        return jax.random.uniform(
            key,
            shape=(self.num_agents,),
            minval=-jnp.pi,
            maxval=jnp.pi,
        )
    
    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], EnvState]:
        """Reset the environment."""
        key, key_pos, key_heading, key_spawn, key_contam_noise, key_loc_noise, key_heading_noise, key_comm, key_data = (
            jax.random.split(key, 9)
        )

        if self.data_num_files > 1:
            data_file_idx = jax.random.randint(key_data, (), 0, self.data_num_files)
        else:
            data_file_idx = jnp.array(0, dtype=jnp.int32)

        if self.spawn_completely_random:
            pos = self._spawn_random_positions(key_pos)
            heading = self._sample_random_headings(key_heading)
        elif self.custom_spawn_location:
            center = jnp.array([self.spawn_center_x, self.spawn_center_y])
            pos = self._spawn_around_center(key_spawn, center)
            heading = self._sample_random_headings(key_heading)
        elif self.spawn_outside_facing_boundary:
            pos, heading = self._spawn_outside_facing_boundary(key_spawn, data_file_idx)
        elif self.spawn_at_boundary:
            pos = self._spawn_at_boundary(key_spawn, data_file_idx)
            heading = self._sample_random_headings(key_heading)
        else:
            pos = self._spawn_random_positions(key_pos)
            heading = self._sample_random_headings(key_heading)

        step = jnp.array(0, dtype=jnp.int32)

        # Initialize contamination tracking
        contam_values = jax.vmap(self._get_contamination_at, in_axes=(0, None, None))(
            pos, step, data_file_idx
        )
        if self.binary_mode:
            prev_contam_state = (contam_values >= self.binary_threshold).astype(jnp.float32)
        else:
            prev_contam_state = contam_values
        contam_time_counter = jnp.zeros(self.num_agents, dtype=jnp.int32)
        contam_noise = self._sample_sensor_noise(key_contam_noise)
        pos_noise = self._sample_location_noise(key_loc_noise)
        heading_noise = self._sample_heading_noise(key_heading_noise)
        comm_mask = self._sample_comm_mask(key_comm)

        # Initialize sample tracking
        samples = jnp.zeros((self.max_samples, 3), dtype=jnp.float32)
        sample_times = jnp.full((self.max_samples,), -1, dtype=jnp.int32)
        sample_known = jnp.zeros((self.max_samples, self.num_agents), dtype=jnp.bool_)
        sample_count = jnp.array(0, dtype=jnp.int32)
        sample_write_idx = jnp.array(0, dtype=jnp.int32)
        samples_per_agent = jnp.zeros(self.num_agents, dtype=jnp.int32)

        # Create initial state
        state = EnvState(
            pos=pos,
            heading=heading,
            prev_contam_state=prev_contam_state,
            contam_time_counter=contam_time_counter,
            contam_noise=contam_noise,
            pos_noise=pos_noise,
            heading_noise=heading_noise,
            comm_mask=comm_mask,
            samples=samples,
            sample_times=sample_times,
            sample_known=sample_known,
            sample_count=sample_count,
            sample_write_idx=sample_write_idx,
            samples_per_agent=samples_per_agent,
            step=step,
            done=jnp.full((self.num_agents,), False),
            data_file_idx=data_file_idx,
            prev_pos=pos.copy(),
            init_pos=pos.copy(),
        )
        
        # Get initial observations
        obs = self.get_obs(state)
        
        return obs, state
    
    def _get_dynamic_index(self, step: chex.Array, data_file_idx: chex.Array) -> chex.Array:
        """Get the data time index for a given step."""
        length = self.data_lengths[data_file_idx]
        step = step.astype(jnp.int32)
        if self.data_loop:
            return jnp.mod(step, length)
        return jnp.minimum(step, length - 1)

    def _get_contamination_at(
        self,
        pos: chex.Array,
        step: chex.Array,
        data_file_idx: chex.Array
    ) -> float:
        """Get contamination value at a position (static or dynamic)."""
        x = jnp.clip(jnp.round(pos[0]).astype(jnp.int32), 0, self.map_width - 1)
        y = jnp.clip(jnp.round(pos[1]).astype(jnp.int32), 0, self.map_height - 1)
        if self.dynamic_mode:
            t_idx = self._get_dynamic_index(step, data_file_idx)
        else:
            t_idx = jnp.array(0, dtype=jnp.int32)
        return self.contamination_data[data_file_idx, t_idx, y, x]

    def get_contamination_map(self, step: int = 0, data_file_idx: int = 0) -> chex.Array:
        """Return the contamination map for a given timestep (dynamic or static)."""
        if self.dynamic_mode:
            t_idx = self._get_dynamic_index(jnp.array(step), jnp.array(data_file_idx))
        else:
            t_idx = jnp.array(0, dtype=jnp.int32)
        return self.contamination_data[data_file_idx, t_idx]

    def _get_contamination_feature(
        self,
        contam_value: chex.Array,
        contam_time: chex.Array,
        prev_contam: chex.Array,
        noise: chex.Array,
    ) -> chex.Array:
        """Get contamination feature for observation."""
        if self.continuous_mode:
            contam_feat = contam_value + noise
            if self.enable_sensor_noise and self.sensor_noise_clip:
                contam_feat = jnp.clip(contam_feat, 0.0, 1.0)
            return contam_feat
        time_value = jnp.minimum(contam_time / self.max_steps, 1.0)
        sign = jnp.where(prev_contam >= 0.5, 1.0, -1.0)
        return sign * time_value

    def _sample_sensor_noise(self, key: chex.PRNGKey) -> chex.Array:
        """Sample sensor noise for continuous contamination features."""
        if not (self.enable_sensor_noise and self.continuous_mode):
            return jnp.zeros(self.num_agents, dtype=jnp.float32)
        if self.sensor_noise_type == "gaussian":
            return jax.random.normal(key, (self.num_agents,)) * self.sensor_noise_scale
        if self.sensor_noise_type == "uniform":
            return jax.random.uniform(
                key,
                (self.num_agents,),
                minval=-self.sensor_noise_scale,
                maxval=self.sensor_noise_scale,
            )
        return jnp.zeros(self.num_agents, dtype=jnp.float32)

    def _sample_location_noise(self, key: chex.PRNGKey) -> chex.Array:
        """Sample observation noise for agent positions (pixels)."""
        if not self.enable_location_noise:
            return jnp.zeros((self.num_agents, 2), dtype=jnp.float32)
        if self.location_noise_type == "gaussian":
            return jax.random.normal(key, (self.num_agents, 2), dtype=jnp.float32) * self.location_noise_scale
        if self.location_noise_type == "uniform":
            return jax.random.uniform(
                key,
                (self.num_agents, 2),
                minval=-self.location_noise_scale,
                maxval=self.location_noise_scale,
                dtype=jnp.float32,
            )
        return jnp.zeros((self.num_agents, 2), dtype=jnp.float32)

    def _sample_heading_noise(self, key: chex.PRNGKey) -> chex.Array:
        """Sample observation noise for agent headings (radians)."""
        if not self.enable_heading_noise:
            return jnp.zeros((self.num_agents,), dtype=jnp.float32)
        if self.heading_noise_type == "gaussian":
            return jax.random.normal(key, (self.num_agents,), dtype=jnp.float32) * self.heading_noise_scale
        if self.heading_noise_type == "uniform":
            return jax.random.uniform(
                key,
                (self.num_agents,),
                minval=-self.heading_noise_scale,
                maxval=self.heading_noise_scale,
                dtype=jnp.float32,
            )
        return jnp.zeros((self.num_agents,), dtype=jnp.float32)

    def _sample_comm_mask(self, key: chex.PRNGKey) -> chex.Array:
        """Sample symmetric communication availability mask."""
        if self.others_all or self.comm_loss_prob <= 0.0:
            return jnp.ones((self.num_agents, self.num_agents), dtype=jnp.bool_)
        keep_prob = 1.0 - self.comm_loss_prob
        mask = jax.random.bernoulli(key, keep_prob, (self.num_agents, self.num_agents))
        upper = jnp.triu(mask, 1)
        return jnp.logical_or(
            jnp.logical_or(upper, upper.T),
            jnp.eye(self.num_agents, dtype=jnp.bool_),
        )

    def _get_active_sample_mask(
        self, sample_times: chex.Array, step: chex.Array
    ) -> chex.Array:
        """Return mask of samples that are still active given longevity."""
        valid = sample_times >= 0
        if not self.use_sample_aging:
            return valid
        age = step - sample_times
        return jnp.logical_and(valid, age <= self.sample_max_age)

    def _get_agent_contam_features(self, state: EnvState) -> chex.Array:
        """Compute per-agent contamination feature values."""
        contam_values = jax.vmap(self._get_contamination_at, in_axes=(0, None, None))(
            state.pos, state.step, state.data_file_idx
        )
        noise = state.contam_noise if self.enable_sensor_noise else jnp.zeros_like(contam_values)
        return self._get_contamination_feature(
            contam_values, state.contam_time_counter, state.prev_contam_state, noise
        )
    
    def _detect_boundary_crossing(
        self,
        prev_pos: chex.Array,
        curr_pos: chex.Array,
        step: chex.Array,
        data_file_idx: chex.Array,
    ) -> Tuple[bool, chex.Array, float]:
        """
        Detect if agent crossed contamination boundary.
        Returns: (crossed, crossing_point, new_label)
        """
        dist = jnp.linalg.norm(curr_pos - prev_pos)
        k = jnp.maximum(2, jnp.ceil(2.0 * dist).astype(jnp.int32))
        k_max = self.crossing_samples_max
        sample_indices = jnp.arange(1, k_max + 1)

        prev_contam = self._get_contamination_at(prev_pos, step, data_file_idx)

        if self.continuous_mode:
            threshold = self.boundary_threshold

            def check_sample(carry, k_val):
                crossed, point, label, prev_c = carry
                active = k_val <= k
                t = k_val.astype(jnp.float32) / k.astype(jnp.float32)
                sample_pos = prev_pos + t * (curr_pos - prev_pos)
                curr_c = self._get_contamination_at(sample_pos, step, data_file_idx)

                new_crossed = (prev_c - threshold) * (curr_c - threshold) < 0
                new_label = (curr_c >= threshold).astype(jnp.float32)

                new_crossed = jnp.logical_and(active, new_crossed)
                point = jnp.where(jnp.logical_and(new_crossed, ~crossed), sample_pos, point)
                label = jnp.where(jnp.logical_and(new_crossed, ~crossed), new_label, label)
                crossed = jnp.logical_or(crossed, new_crossed)
                prev_c = jnp.where(active, curr_c, prev_c)

                return (crossed, point, label, prev_c), None
        else:
            threshold = self.binary_threshold

            def check_sample(carry, k_val):
                crossed, point, label, prev_c = carry
                active = k_val <= k
                t = k_val.astype(jnp.float32) / k.astype(jnp.float32)
                sample_pos = prev_pos + t * (curr_pos - prev_pos)
                curr_c = self._get_contamination_at(sample_pos, step, data_file_idx)

                prev_state = prev_c >= threshold
                curr_state = curr_c >= threshold
                new_crossed = prev_state != curr_state
                new_label = curr_state.astype(jnp.float32)

                new_crossed = jnp.logical_and(active, new_crossed)
                point = jnp.where(jnp.logical_and(new_crossed, ~crossed), sample_pos, point)
                label = jnp.where(jnp.logical_and(new_crossed, ~crossed), new_label, label)
                crossed = jnp.logical_or(crossed, new_crossed)
                prev_c = jnp.where(active, curr_c, prev_c)

                return (crossed, point, label, prev_c), None

        init_carry = (False, jnp.zeros(2), 0.0, prev_contam)
        (crossed, crossing_point, new_label, _), _ = lax.scan(
            check_sample, init_carry, sample_indices
        )

        return crossed, crossing_point, new_label
    
    def _is_in_exclusion_zone(
        self, pos: chex.Array, samples: chex.Array, sample_times: chex.Array, step: chex.Array
    ) -> bool:
        """Check if position is within exclusion radius of any active sample."""
        active_mask = self._get_active_sample_mask(sample_times, step)
        dists = jnp.linalg.norm(samples[:, :2] - pos, axis=1)
        dists = jnp.where(active_mask, dists, jnp.inf)
        min_dist = jnp.min(dists)
        return min_dist <= self.exclusion_radius
    
    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: Dict[str, chex.Array]
    ) -> Tuple[Dict[str, chex.Array], EnvState, Dict[str, float], Dict[str, bool], Dict]:
        """Execute one environment step."""
        key, key_contam_noise, key_loc_noise, key_heading_noise, key_comm = jax.random.split(
            key, 5
        )

        # Convert actions dict to array
        action_array = jnp.array([actions[agent] for agent in self.agents])

        angular_delta = self.turn_multipliers[action_array.astype(jnp.int32)] * self.turn_rate

        # Update agent headings and positions
        new_heading = (state.heading + angular_delta + jnp.pi) % (2 * jnp.pi) - jnp.pi
        dx = self.speed * jnp.cos(new_heading)
        dy = self.speed * jnp.sin(new_heading)
        new_pos = state.pos + jnp.stack([dx, dy], axis=1)

        # Handle boundary conditions
        max_x = float(self.map_width - 1)
        max_y = float(self.map_height - 1)
        if self.reflect_on_bounds:
            x = new_pos[:, 0]
            y = new_pos[:, 1]

            hit_x_low = x < 0.0
            hit_x_high = x > max_x
            hit_y_low = y < 0.0
            hit_y_high = y > max_y
            hit_x = jnp.logical_or(hit_x_low, hit_x_high)
            hit_y = jnp.logical_or(hit_y_low, hit_y_high)

            x = jnp.where(hit_x_low, -x, x)
            x = jnp.where(hit_x_high, 2.0 * max_x - x, x)
            y = jnp.where(hit_y_low, -y, y)
            y = jnp.where(hit_y_high, 2.0 * max_y - y, y)
            new_pos = jnp.stack([x, y], axis=1)
            new_pos = jnp.clip(
                new_pos,
                jnp.array([0.0, 0.0]),
                jnp.array([max_x, max_y]),
            )

            new_heading = jnp.where(hit_x, jnp.pi - new_heading, new_heading)
            new_heading = jnp.where(hit_y, -new_heading, new_heading)
            new_heading = (new_heading + jnp.pi) % (2 * jnp.pi) - jnp.pi
        else:
            new_pos = jnp.clip(
                new_pos,
                jnp.array([0.0, 0.0]),
                jnp.array([max_x, max_y]),
            )

        # Detect boundary crossings for each agent
        def process_agent(i):
            crossed, point, label = self._detect_boundary_crossing(
                state.prev_pos[i], new_pos[i], state.step, state.data_file_idx
            )
            return crossed, point, label

        crossings = jax.vmap(process_agent)(jnp.arange(self.num_agents))
        crossed, crossing_points, crossing_labels = crossings

        # Exclusion check
        active_mask = self._get_active_sample_mask(state.sample_times, state.step)
        sample_xy = state.samples[:, :2]
        dists = jnp.linalg.norm(
            sample_xy[None, :, :] - crossing_points[:, None, :],
            axis=-1,
        )
        dists = jnp.where(active_mask[None, :], dists, jnp.inf)
        min_dists = jnp.min(dists, axis=1)
        valid_crossings = jnp.logical_and(crossed, min_dists > self.exclusion_radius)

        # Update samples (shared global buffer) and per-sample knowledge (who has learned each sample).
        num_new_samples = jnp.sum(valid_crossings)
        valid_crossings_int = valid_crossings.astype(jnp.int32)
        cumsum = jnp.cumsum(valid_crossings_int)
        sample_data_all = jnp.concatenate([crossing_points, crossing_labels[:, None]], axis=1)
        new_step = state.step + 1
        agent_one_hot = jnp.eye(self.num_agents, dtype=jnp.bool_)

        def update_samples(samples, sample_times, sample_known, indices, should_update):
            def update_sample(carry, agent_data):
                samples, sample_times, sample_known = carry
                idx, sample_data, is_valid, agent_idx = agent_data
                safe_idx = jnp.clip(idx, 0, self.max_samples - 1)

                def do_update(c):
                    samples, sample_times, sample_known = c
                    samples = samples.at[safe_idx].set(sample_data)
                    sample_times = sample_times.at[safe_idx].set(new_step)
                    sample_known = sample_known.at[safe_idx].set(agent_one_hot[agent_idx])
                    return samples, sample_times, sample_known

                samples, sample_times, sample_known = lax.cond(
                    is_valid,
                    do_update,
                    lambda c: c,
                    (samples, sample_times, sample_known),
                )
                return (samples, sample_times, sample_known), None

            (samples, sample_times, sample_known), _ = lax.scan(
                update_sample,
                (samples, sample_times, sample_known),
                (indices, sample_data_all, should_update, jnp.arange(self.num_agents)),
            )
            return samples, sample_times, sample_known

        if self.use_sample_aging:
            indices = (state.sample_write_idx + cumsum - 1) % self.max_samples
            new_samples, new_sample_times, new_sample_known = update_samples(
                state.samples, state.sample_times, state.sample_known, indices, valid_crossings
            )
            new_sample_write_idx = (state.sample_write_idx + num_new_samples) % self.max_samples
        else:
            indices = state.sample_count + cumsum - 1
            within_bounds = indices < self.max_samples
            should_update = jnp.logical_and(valid_crossings, within_bounds)
            new_samples, new_sample_times, new_sample_known = update_samples(
                state.samples, state.sample_times, state.sample_known, indices, should_update
            )
            new_sample_write_idx = state.sample_write_idx

        # Update per-agent sample counts
        new_samples_per_agent = state.samples_per_agent + valid_crossings.astype(jnp.int32)
        new_active_mask = self._get_active_sample_mask(new_sample_times, new_step)
        new_sample_count = jnp.sum(new_active_mask).astype(jnp.int32)

        # Rewards (per-agent)
        boundary_reward = valid_crossings.astype(jnp.float32) * self.r_boundary_crossing

        # Agent-agent collisions
        if self.collision_radius > 0:
            diff = new_pos[:, None, :] - new_pos[None, :, :]
            dists = jnp.linalg.norm(diff, axis=-1)
            mask = jnp.logical_not(jnp.eye(self.num_agents, dtype=jnp.bool_))
            collisions = jnp.logical_and(dists < self.collision_radius, mask)
            agent_collision_counts = jnp.sum(collisions, axis=1)
        else:
            agent_collision_counts = jnp.zeros((self.num_agents,), dtype=jnp.int32)
        agent_collision_penalty = agent_collision_counts * self.agent_collision_penalty
        rewards_vec = boundary_reward + agent_collision_penalty

        # Update contamination tracking
        contam_values = jax.vmap(self._get_contamination_at, in_axes=(0, None, None))(
            new_pos, new_step, state.data_file_idx
        )
        if self.binary_mode:
            new_contam_state = (contam_values >= self.binary_threshold).astype(jnp.float32)
            contam_changed = new_contam_state != state.prev_contam_state
            new_contam_time_counter = jnp.where(
                contam_changed,
                jnp.zeros_like(state.contam_time_counter),
                state.contam_time_counter + 1,
            )
        else:
            new_contam_state = contam_values
            new_contam_time_counter = state.contam_time_counter
        new_contam_noise = self._sample_sensor_noise(key_contam_noise)
        new_pos_noise = self._sample_location_noise(key_loc_noise)
        new_heading_noise = self._sample_heading_noise(key_heading_noise)
        new_comm_mask = self._sample_comm_mask(key_comm)

        # Communication-gated sample sharing: agents exchange knowledge of samples only when a link is available.
        # This updates *who knows which samples*, but does not change the global sample buffer itself.
        if self.others_all:
            comm_adj = jnp.ones((self.num_agents, self.num_agents), dtype=jnp.bool_)
        else:
            diff = new_pos[:, None, :] - new_pos[None, :, :]
            pair_dists = jnp.linalg.norm(diff, axis=-1)
            within = pair_dists <= self.comm_radius
            comm_adj = jnp.logical_and(within, new_comm_mask)
        comm_adj = jnp.logical_or(comm_adj, jnp.eye(self.num_agents, dtype=jnp.bool_))
        new_sample_known = jnp.any(
            new_sample_known[:, None, :] & comm_adj[None, :, :],
            axis=2,
        )

        # Check if episode is done
        done_flag = new_step >= self.max_steps
        done = jnp.full((self.num_agents,), done_flag)

        # Create new state
        new_state = EnvState(
            pos=new_pos,
            heading=new_heading,
            prev_contam_state=new_contam_state,
            contam_time_counter=new_contam_time_counter,
            contam_noise=new_contam_noise,
            pos_noise=new_pos_noise,
            heading_noise=new_heading_noise,
            comm_mask=new_comm_mask,
            samples=new_samples,
            sample_times=new_sample_times,
            sample_known=new_sample_known,
            sample_count=new_sample_count,
            sample_write_idx=new_sample_write_idx,
            samples_per_agent=new_samples_per_agent,
            step=new_step,
            done=done,
            data_file_idx=state.data_file_idx,
            prev_pos=new_pos,
            init_pos=state.init_pos,
        )

        # Get observations
        obs = self.get_obs(new_state)

        # Create reward and done dicts
        rewards = {agent: rewards_vec[i] for i, agent in enumerate(self.agents)}
        dones = {agent: done_flag for agent in self.agents}
        dones["__all__"] = done_flag

        info = {
            "sample_count": jnp.full((self.num_agents,), new_sample_count, dtype=jnp.float32),
            "samples_per_agent": new_samples_per_agent.astype(jnp.float32),
        }

        return obs, new_state, rewards, dones, info
    
    def get_obs(self, state: EnvState) -> Dict[str, chex.Array]:
        """Generate entity-based observations for all agents."""
        contam_features = self._get_agent_contam_features(state)
        active_mask = self._get_active_sample_mask(state.sample_times, state.step)

        pos_obs = state.pos
        if self.enable_location_noise:
            pos_obs = pos_obs + state.pos_noise
            if self.location_noise_clip:
                pos_obs = jnp.clip(
                    pos_obs,
                    jnp.array([0.0, 0.0]),
                    jnp.array([self.map_width - 1, self.map_height - 1]),
                )

        heading_obs = state.heading
        if self.enable_heading_noise:
            heading_obs = heading_obs + state.heading_noise
            if self.heading_noise_wrap:
                heading_obs = (heading_obs + jnp.pi) % (2 * jnp.pi) - jnp.pi

        # Precompute per-agent proximity sensors once (they depend on the agent position and
        # the samples this agent knows about), then share them via comm-radius masking.
        if self.use_proximity_sensors:
            prox_all = jax.vmap(
                lambda p, known: self._compute_proximity(p, state.samples, active_mask, known)
            )(state.pos, state.sample_known.T)  # (n_agents, 8)
        else:
            prox_all = None

        def get_agent_obs(agent_idx: int) -> chex.Array:
            agent_pos_true = state.pos[agent_idx]
            agent_pos_obs = pos_obs[agent_idx]
            spawn_rel = (agent_pos_obs - state.init_pos[agent_idx]) / self._max_travel_distance

            def create_agent_entity(other_idx: int) -> chex.Array:
                other_pos_true = state.pos[other_idx]
                other_pos_obs = pos_obs[other_idx]

                # Other entities are egocentric; the self entity encodes spawn-relative displacement.
                rel_x_ego = (other_pos_obs[0] - agent_pos_obs[0]) / self.map_width
                rel_y_ego = (other_pos_obs[1] - agent_pos_obs[1]) / self.map_height
                is_self = other_idx == agent_idx
                rel_x = jnp.where(is_self, spawn_rel[0], rel_x_ego)
                rel_y = jnp.where(is_self, spawn_rel[1], rel_y_ego)

                heading = heading_obs[other_idx]
                sin_h = jnp.sin(heading)
                cos_h = jnp.cos(heading)
                contam_feat = contam_features[other_idx]

                core = jnp.array([rel_x, rel_y, sin_h, cos_h, contam_feat])

                if self.use_proximity_sensors:
                    core = jnp.concatenate([core, prox_all[other_idx]])

                is_self_feat = jnp.array(
                    [jnp.where(is_self, 1.0, 0.0)], dtype=jnp.float32
                )
                core = jnp.concatenate([core, is_self_feat])
                if self.others_all:
                    within_comm_range = jnp.array(True)
                else:
                    dist_to_other = jnp.linalg.norm(other_pos_true - agent_pos_true)
                    within_comm_range = dist_to_other <= self.comm_radius
                visible = jnp.logical_and(within_comm_range, state.comm_mask[agent_idx, other_idx])
                visible = jnp.logical_or(visible, is_self)
                return jnp.where(visible, core, jnp.zeros_like(core))

            return jax.vmap(create_agent_entity)(jnp.arange(self.num_agents))

        obs_array = jax.vmap(get_agent_obs)(jnp.arange(self.num_agents))
        return {agent: obs_array[i] for i, agent in enumerate(self.agents)}
    
    def _compute_proximity(
        self,
        agent_pos: chex.Array,
        samples: chex.Array,
        active_mask: chex.Array,
        known_mask: chex.Array,
    ) -> chex.Array:
        """
        Compute 8-directional proximity sensors.
        
        Returns proximity values in [0, 1] where:
        - 0 means no sample detected in that direction (beyond prox_D_max)
        - 1 means closest, 0 means farthest/non-detected
        
        The 8 directions are north-oriented sectors of 45 degrees each.
        """
        sample_pos = samples[:, :2]
        delta = sample_pos - agent_pos[None, :]
        dx = delta[:, 0]
        dy = delta[:, 1]

        dist = jnp.linalg.norm(delta, axis=1)

        # Sector 0 = North, 1 = NE, 2 = E, 3 = SE, 4 = S, 5 = SW, 6 = W, 7 = NW
        angle = jnp.arctan2(dx, -dy)  # North = 0
        angle_deg = jnp.degrees(angle) % 360
        sector = ((angle_deg + 22.5) / 45.0).astype(jnp.int32) % 8

        is_valid = jnp.logical_and(
            jnp.logical_and(active_mask, known_mask),
            dist <= self.prox_D_max,
        )
        dist = jnp.where(is_valid, dist, jnp.inf)

        sector_oh = jax.nn.one_hot(sector, 8, dtype=jnp.float32)
        candidates = jnp.where(sector_oh > 0.0, dist[:, None], jnp.inf)
        min_distances = jnp.min(candidates, axis=0)

        prox = 1.0 - jnp.minimum(min_distances / self.prox_D_max, 1.0)
        return jnp.where(min_distances == jnp.inf, 0.0, prox)
    
    @property
    def name(self) -> str:
        """Environment name."""
        return "Plume"
    
    @property
    def agent_classes(self) -> dict:
        """Agent classes (all agents are the same class)."""
        return {"agents": self.agents}
    
    def action_space(self, agent: str) -> spaces.Discrete:
        """Action space for agent."""
        return self.action_spaces[agent]
    
    def observation_space(self, agent: str) -> spaces.Box:
        """Observation space for agent."""
        return self.observation_spaces[agent]

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: EnvState) -> Dict[str, chex.Array]:
        """All actions are always available in this environment."""
        avail = jnp.ones((self.num_agents, self.num_actions), dtype=jnp.int32)
        return {agent: avail[i] for i, agent in enumerate(self.agents)}
