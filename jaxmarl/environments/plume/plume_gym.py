"""
Gym-like (NumPy) Plume environment for inference without JAX.
"""
from __future__ import annotations

import os
import glob
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np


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


def load_contamination_data(path: str, data_key: str) -> Tuple[np.ndarray, List[str]]:
    """Load contamination data from a .npz file or directory."""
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
        return np.array([]), files

    if not os.path.exists(path):
        raise FileNotFoundError(f"Contamination data file not found: {path}")
    return _load_npz_array(path, data_key), [path]


class Discrete:
    """Minimal discrete space for gym-like usage."""

    def __init__(self, n: int):
        self.n = n
        self.shape = ()

    def sample(self, rng: np.random.Generator):
        return int(rng.integers(0, self.n))


class Box:
    """Minimal continuous space for gym-like usage."""

    def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype=np.float32):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, rng: np.random.Generator):
        return rng.uniform(self.low, self.high, size=self.shape).astype(self.dtype)


@dataclass
class GymState:
    pos: np.ndarray
    heading: np.ndarray
    prev_contam_state: np.ndarray
    contam_time_counter: np.ndarray
    contam_noise: np.ndarray
    pos_noise: np.ndarray
    heading_noise: np.ndarray
    comm_mask: np.ndarray
    samples: np.ndarray
    sample_times: np.ndarray
    sample_known: np.ndarray
    sample_count: int
    sample_write_idx: int
    samples_per_agent: np.ndarray
    step: int
    done: np.ndarray
    data_file_idx: int
    prev_pos: np.ndarray
    init_pos: np.ndarray


class PlumeGymEnv:
    """NumPy Plume environment for inference without JAX."""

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
        **kwargs,
    ):
        self.num_agents = num_agents
        self.map_width = map_width
        self.map_height = map_height
        self.max_steps = max_steps
        self.speed = speed
        self.turn_rate = turn_rate
        self.turn_multipliers = np.array(turn_multipliers, dtype=np.float32)
        self.num_actions = len(turn_multipliers)
        self._max_travel_distance = float(max(self.speed * self.max_steps, 1e-6))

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
                "PlumeGymEnv no longer supports boats, direct-angle control, or sample deduplication. "
                f"Remove these kwargs: {sorted(unexpected_removed)}"
            )

        self.exclusion_radius = exclusion_radius
        self.comm_radius = comm_radius
        self.prox_D_max = prox_D_max
        self.r_boundary_crossing = r_boundary_crossing
        self.collision_radius = collision_radius
        self.agent_collision_penalty = agent_collision_penalty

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

        if self.sample_longevity >= 1.0:
            self.sample_max_age = max_steps
            self.use_sample_aging = False
        else:
            self.sample_max_age = max(1, int(round(self.sample_longevity * max_steps)))
            self.use_sample_aging = True

        self.spawn_completely_random = spawn_completely_random
        self.spawn_at_boundary = spawn_at_boundary
        self.spawn_outside_facing_boundary = spawn_outside_facing_boundary
        self.spawn_distance_from_boundary = spawn_distance_from_boundary
        self.spawn_radius = spawn_radius
        self.custom_spawn_location = custom_spawn_location
        self.spawn_center_x = spawn_center_x
        self.spawn_center_y = spawn_center_y

        self.contamination_data = None
        self.data_files = []
        self.data_length = 0
        self.data_file_idx = 0
        self.data_is_dir = False
        self.data_key = data_key

        if data_path is None:
            raise ValueError("data_path must be provided (synthetic fallback removed).")

        data, files = load_contamination_data(data_path, data_key)
        self.data_files = files
        self.data_is_dir = data.size == 0
        if data.size:
            self.contamination_data = data
            self.data_length = data.shape[0]
            self.map_height, self.map_width = data.shape[1], data.shape[2]
            self.contamination_map = data[0]
        else:
            # Directory mode: load per-episode but use first file for sizing
            first = _load_npz_array(files[0], data_key)
            self.data_length = first.shape[0]
            self.map_height, self.map_width = first.shape[1], first.shape[2]
            self.contamination_map = first[0]

        self.dynamic_mode = bool(self.dynamic_mode or self.data_length > 1)

        self._boundary_pixels = None
        self._boundary_normals = None
        self._boundary_pixels_all: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._boundary_normals_all: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._maybe_precompute_boundary()

        self.entity_feat_dim = 5 + (8 if self.use_proximity_sensors else 0) + 1
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]

        self.action_space = Discrete(self.num_actions)

        self.rng = np.random.default_rng()
        self.state: Optional[GymState] = None

    def _maybe_precompute_boundary(self):
        need_boundary = self.spawn_at_boundary or self.spawn_outside_facing_boundary
        if not need_boundary:
            return
        if not self.data_files:
            raise ValueError("No episode files available to precompute boundaries.")

        pixels_all: List[Tuple[np.ndarray, np.ndarray]] = []
        normals_all: List[Tuple[np.ndarray, np.ndarray]] = []

        for fpath in self.data_files:
            if self.data_is_dir:
                arr = _load_npz_array(fpath, self.data_key)
                frame0 = arr[0]
            else:
                # Single-file mode: reuse already loaded contamination data.
                frame0 = self.contamination_data[0]

            pixels = self._precompute_boundary_pixels(frame0)
            pixels_all.append(pixels)
            if self.spawn_outside_facing_boundary:
                normals_all.append(self._precompute_boundary_normals(frame0, pixels))

        self._boundary_pixels_all = pixels_all
        self._boundary_normals_all = normals_all if self.spawn_outside_facing_boundary else None

        # Set current pointers for the currently selected episode.
        self._boundary_pixels = self._boundary_pixels_all[self.data_file_idx]
        if self._boundary_normals_all is not None:
            self._boundary_normals = self._boundary_normals_all[self.data_file_idx]

    def _precompute_boundary_pixels(self, contam_map: np.ndarray):
        threshold = self.boundary_threshold if self.continuous_mode else self.binary_threshold
        mask = (contam_map >= threshold).astype(np.float32)
        grad_x = np.abs(np.diff(mask, axis=1, append=mask[:, -1:]))
        grad_y = np.abs(np.diff(mask, axis=0, append=mask[-1:, :]))
        gradient_mag = grad_x + grad_y
        boundary_mask = gradient_mag > 0.5
        boundary_indices = np.argwhere(boundary_mask)
        if len(boundary_indices) == 0:
            return (
                np.array([self.map_width / 2], dtype=np.float32),
                np.array([self.map_height / 2], dtype=np.float32),
            )
        boundary_y = boundary_indices[:, 0].astype(np.float32)
        boundary_x = boundary_indices[:, 1].astype(np.float32)
        max_boundary_points = 50000
        if len(boundary_x) > max_boundary_points:
            idx = np.linspace(0, len(boundary_x) - 1, max_boundary_points, dtype=np.int32)
            boundary_x = boundary_x[idx]
            boundary_y = boundary_y[idx]
        return boundary_x, boundary_y

    def _precompute_boundary_normals(self, contam_map: np.ndarray, boundary_pixels):
        boundary_x, boundary_y = boundary_pixels
        grad_y, grad_x = np.gradient(contam_map.astype(np.float32))
        bx = boundary_x.astype(np.int32)
        by = boundary_y.astype(np.int32)
        gx = grad_x[by, bx]
        gy = grad_y[by, bx]
        norm = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
        gx /= norm
        gy /= norm
        return gx.astype(np.float32), gy.astype(np.float32)

    def _get_dynamic_index(self, step: int) -> int:
        if self.data_length <= 0:
            return 0
        if self.data_loop:
            return int(step % self.data_length)
        return int(min(step, self.data_length - 1))

    def _get_contamination_at(self, pos: np.ndarray, step: int) -> float:
        x = int(np.clip(round(pos[0]), 0, self.map_width - 1))
        y = int(np.clip(round(pos[1]), 0, self.map_height - 1))
        if self.dynamic_mode:
            t_idx = self._get_dynamic_index(step)
        else:
            t_idx = 0
        return float(self.contamination_data[t_idx, y, x])

    def _get_contamination_feature(
        self, contam_value: float, contam_time: int, prev_contam: float, noise: float
    ) -> float:
        if self.continuous_mode:
            contam_feat = contam_value + noise
            if self.enable_sensor_noise and self.sensor_noise_clip:
                contam_feat = float(np.clip(contam_feat, 0.0, 1.0))
            return float(contam_feat)
        time_value = min(contam_time / self.max_steps, 1.0)
        sign = 1.0 if prev_contam >= 0.5 else -1.0
        return sign * time_value

    def _sample_sensor_noise(self) -> np.ndarray:
        if not (self.enable_sensor_noise and self.continuous_mode):
            return np.zeros(self.num_agents, dtype=np.float32)
        if self.sensor_noise_type == "gaussian":
            return self.rng.normal(0.0, self.sensor_noise_scale, size=self.num_agents).astype(np.float32)
        if self.sensor_noise_type == "uniform":
            return self.rng.uniform(
                -self.sensor_noise_scale, self.sensor_noise_scale, size=self.num_agents
            ).astype(np.float32)
        return np.zeros(self.num_agents, dtype=np.float32)

    def _sample_location_noise(self) -> np.ndarray:
        if not self.enable_location_noise:
            return np.zeros((self.num_agents, 2), dtype=np.float32)
        if self.location_noise_type == "gaussian":
            return self.rng.normal(0.0, self.location_noise_scale, size=(self.num_agents, 2)).astype(
                np.float32
            )
        if self.location_noise_type == "uniform":
            return self.rng.uniform(
                -self.location_noise_scale, self.location_noise_scale, size=(self.num_agents, 2)
            ).astype(np.float32)
        return np.zeros((self.num_agents, 2), dtype=np.float32)

    def _sample_heading_noise(self) -> np.ndarray:
        if not self.enable_heading_noise:
            return np.zeros((self.num_agents,), dtype=np.float32)
        if self.heading_noise_type == "gaussian":
            return self.rng.normal(0.0, self.heading_noise_scale, size=(self.num_agents,)).astype(np.float32)
        if self.heading_noise_type == "uniform":
            return self.rng.uniform(-self.heading_noise_scale, self.heading_noise_scale, size=(self.num_agents,)).astype(
                np.float32
            )
        return np.zeros((self.num_agents,), dtype=np.float32)

    def _sample_comm_mask(self) -> np.ndarray:
        if self.others_all or self.comm_loss_prob <= 0.0:
            return np.ones((self.num_agents, self.num_agents), dtype=bool)
        keep = self.rng.random((self.num_agents, self.num_agents)) < (1.0 - self.comm_loss_prob)
        upper = np.triu(keep, 1)
        mask = upper | upper.T
        np.fill_diagonal(mask, True)
        return mask.astype(bool)

    def _get_active_sample_mask(self, sample_times: np.ndarray, step: int) -> np.ndarray:
        valid = sample_times >= 0
        if not self.use_sample_aging:
            return valid
        age = step - sample_times
        return valid & (age <= self.sample_max_age)

    def _detect_boundary_crossing(self, prev_pos: np.ndarray, curr_pos: np.ndarray, step: int):
        dist = np.linalg.norm(curr_pos - prev_pos)
        k = max(2, int(np.ceil(2.0 * dist)))
        prev_c = self._get_contamination_at(prev_pos, step)
        for i in range(1, k + 1):
            t = i / k
            sample_pos = prev_pos + t * (curr_pos - prev_pos)
            curr_c = self._get_contamination_at(sample_pos, step)
            if self.continuous_mode:
                crossed = (prev_c - self.boundary_threshold) * (curr_c - self.boundary_threshold) < 0
                label = 1.0 if curr_c >= self.boundary_threshold else 0.0
            else:
                prev_state = prev_c >= self.binary_threshold
                curr_state = curr_c >= self.binary_threshold
                crossed = prev_state != curr_state
                label = 1.0 if curr_state else 0.0
            if crossed:
                return True, sample_pos.astype(np.float32), float(label)
            prev_c = curr_c
        return False, np.zeros(2, dtype=np.float32), 0.0

    def _compute_proximity(
        self,
        agent_pos: np.ndarray,
        samples: np.ndarray,
        active_mask: np.ndarray,
        known_mask: np.ndarray,
    ):
        proximity = np.zeros(8, dtype=np.float32)
        for idx, sample in enumerate(samples):
            if not active_mask[idx] or not known_mask[idx]:
                continue
            sample_pos = sample[:2]
            dx = sample_pos[0] - agent_pos[0]
            dy = sample_pos[1] - agent_pos[1]
            dist = np.sqrt(dx ** 2 + dy ** 2)
            if dist > self.prox_D_max:
                continue
            angle = np.arctan2(dx, -dy)
            angle_deg = np.degrees(angle) % 360
            sector = int((angle_deg + 22.5) / 45.0) % 8
            prox_val = 1.0 - min(dist / self.prox_D_max, 1.0)
            proximity[sector] = max(proximity[sector], prox_val)
        return proximity

    def _spawn_random_positions(self):
        return self.rng.uniform(
            [0.0, 0.0],
            [self.map_width - 1, self.map_height - 1],
            size=(self.num_agents, 2),
        ).astype(np.float32)

    def _spawn_around_center(self, center: np.ndarray):
        offsets = self.rng.uniform(
            -self.spawn_radius, self.spawn_radius, size=(self.num_agents, 2)
        ).astype(np.float32)
        pos = center + offsets
        pos[:, 0] = np.clip(pos[:, 0], 0.0, self.map_width - 1)
        pos[:, 1] = np.clip(pos[:, 1], 0.0, self.map_height - 1)
        return pos

    def _spawn_at_boundary(self):
        """Spawn agents near the contamination boundary.

        Matches the JAX `Plume` behavior: each agent spawns around an independently
        sampled boundary pixel (no shared center) to avoid early clustering.
        """
        boundary_x, boundary_y = self._boundary_pixels
        idx = self.rng.integers(0, len(boundary_x), size=self.num_agents)
        centers = np.stack([boundary_x[idx], boundary_y[idx]], axis=1).astype(np.float32)

        offsets = self.rng.uniform(
            -self.spawn_radius, self.spawn_radius, size=(self.num_agents, 2)
        ).astype(np.float32)
        pos = centers + offsets
        pos[:, 0] = np.clip(pos[:, 0], 0.0, self.map_width - 1)
        pos[:, 1] = np.clip(pos[:, 1], 0.0, self.map_height - 1)
        return pos

    def _spawn_outside_facing_boundary(self):
        boundary_x, boundary_y = self._boundary_pixels
        idx = int(self.rng.integers(0, len(boundary_x)))
        center = np.array([boundary_x[idx], boundary_y[idx]], dtype=np.float32)
        if self._boundary_normals is not None:
            nx, ny = self._boundary_normals
            normal = np.array([nx[idx], ny[idx]], dtype=np.float32)
            norm = np.linalg.norm(normal)
        else:
            norm = 0.0
        if norm < 1e-3:
            angle = float(self.rng.uniform(-np.pi, np.pi))
            direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        else:
            direction = normal / norm
        spawn_center = center - direction * self.spawn_distance_from_boundary
        spawn_center[0] = np.clip(spawn_center[0], 0.0, self.map_width - 1)
        spawn_center[1] = np.clip(spawn_center[1], 0.0, self.map_height - 1)
        pos = self._spawn_around_center(spawn_center)
        heading = float(np.arctan2(direction[1], direction[0]))
        headings = np.full((self.num_agents,), heading, dtype=np.float32)
        return pos, headings

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.data_is_dir:
            # Directory mode: load a random file per episode
            self.data_file_idx = int(self.rng.integers(0, len(self.data_files)))
            self.contamination_data = _load_npz_array(self.data_files[self.data_file_idx], self.data_key)
            self.data_length = self.contamination_data.shape[0]
            self.map_height, self.map_width = self.contamination_data.shape[1], self.contamination_data.shape[2]
            self.contamination_map = self.contamination_data[0]
            self.dynamic_mode = bool(self.dynamic_mode or self.data_length > 1)
            if self._boundary_pixels_all is not None:
                self._boundary_pixels = self._boundary_pixels_all[self.data_file_idx]
            if self._boundary_normals_all is not None:
                self._boundary_normals = self._boundary_normals_all[self.data_file_idx]

        if self.spawn_completely_random:
            pos = self._spawn_random_positions()
            heading = self.rng.uniform(-np.pi, np.pi, size=self.num_agents).astype(np.float32)
        elif self.custom_spawn_location:
            center = np.array([self.spawn_center_x, self.spawn_center_y], dtype=np.float32)
            pos = self._spawn_around_center(center)
            heading = self.rng.uniform(-np.pi, np.pi, size=self.num_agents).astype(np.float32)
        elif self.spawn_outside_facing_boundary:
            pos, heading = self._spawn_outside_facing_boundary()
        elif self.spawn_at_boundary:
            pos = self._spawn_at_boundary()
            heading = self.rng.uniform(-np.pi, np.pi, size=self.num_agents).astype(np.float32)
        else:
            pos = self._spawn_random_positions()
            heading = self.rng.uniform(-np.pi, np.pi, size=self.num_agents).astype(np.float32)

        contam_values = np.array(
            [self._get_contamination_at(pos[i], 0) for i in range(self.num_agents)], dtype=np.float32
        )
        if self.binary_mode:
            prev_contam_state = (contam_values >= self.binary_threshold).astype(np.float32)
        else:
            prev_contam_state = contam_values
        contam_time_counter = np.zeros(self.num_agents, dtype=np.int32)
        contam_noise = self._sample_sensor_noise()
        pos_noise = self._sample_location_noise()
        heading_noise = self._sample_heading_noise()
        comm_mask = self._sample_comm_mask()

        samples = np.zeros((self.max_samples, 3), dtype=np.float32)
        sample_times = np.full((self.max_samples,), -1, dtype=np.int32)
        sample_known = np.zeros((self.max_samples, self.num_agents), dtype=bool)
        samples_per_agent = np.zeros(self.num_agents, dtype=np.int32)

        self.state = GymState(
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
            sample_count=0,
            sample_write_idx=0,
            samples_per_agent=samples_per_agent,
            step=0,
            done=np.zeros(self.num_agents, dtype=bool),
            data_file_idx=self.data_file_idx,
            prev_pos=pos.copy(),
            init_pos=pos.copy(),
        )

        return self.get_obs(), {}

    def get_obs(self) -> Dict[str, np.ndarray]:
        state = self.state
        contam_features = np.array(
            [
                self._get_contamination_feature(
                    self._get_contamination_at(state.pos[i], state.step),
                    state.contam_time_counter[i],
                    state.prev_contam_state[i],
                    state.contam_noise[i],
                )
                for i in range(self.num_agents)
            ],
            dtype=np.float32,
        )
        active_mask = self._get_active_sample_mask(state.sample_times, state.step)

        pos_obs = state.pos
        if self.enable_location_noise:
            pos_obs = pos_obs + state.pos_noise
            if self.location_noise_clip:
                pos_obs[:, 0] = np.clip(pos_obs[:, 0], 0.0, self.map_width - 1)
                pos_obs[:, 1] = np.clip(pos_obs[:, 1], 0.0, self.map_height - 1)

        heading_obs = state.heading
        if self.enable_heading_noise:
            heading_obs = heading_obs + state.heading_noise
            if self.heading_noise_wrap:
                heading_obs = (heading_obs + np.pi) % (2 * np.pi) - np.pi

        prox_all = None
        if self.use_proximity_sensors:
            prox_all = np.stack(
                [
                    self._compute_proximity(
                        state.pos[i],
                        state.samples,
                        active_mask,
                        state.sample_known[:, i],
                    )
                    for i in range(self.num_agents)
                ],
                axis=0,
            ).astype(np.float32)  # (A, 8)

        obs = {}
        for agent_idx, agent_name in enumerate(self.agents):
            agent_pos_true = state.pos[agent_idx]
            agent_pos_obs = pos_obs[agent_idx]
            spawn_rel = (agent_pos_obs - state.init_pos[agent_idx]) / self._max_travel_distance
            entities = []
            for other_idx in range(self.num_agents):
                other_pos_true = state.pos[other_idx]
                other_pos_obs = pos_obs[other_idx]
                is_self = other_idx == agent_idx
                rel_x_ego = (other_pos_obs[0] - agent_pos_obs[0]) / self.map_width
                rel_y_ego = (other_pos_obs[1] - agent_pos_obs[1]) / self.map_height
                rel_x = float(spawn_rel[0]) if is_self else float(rel_x_ego)
                rel_y = float(spawn_rel[1]) if is_self else float(rel_y_ego)
                sin_h = np.sin(heading_obs[other_idx])
                cos_h = np.cos(heading_obs[other_idx])
                core = np.array([rel_x, rel_y, sin_h, cos_h, contam_features[other_idx]], dtype=np.float32)
                if self.use_proximity_sensors:
                    core = np.concatenate([core, prox_all[other_idx]])
                core = np.concatenate([core, np.array([1.0 if is_self else 0.0], dtype=np.float32)])
                if is_self:
                    visible = True
                else:
                    if self.others_all:
                        visible = True
                    else:
                        dist = np.linalg.norm(other_pos_true - agent_pos_true)
                        visible = (dist <= self.comm_radius) and bool(state.comm_mask[agent_idx, other_idx])
                entities.append(core if visible else np.zeros_like(core))

            obs[agent_name] = np.stack(entities, axis=0)

        return obs

    def step(self, actions: Dict[str, float]):
        state = self.state
        action_array = np.array([actions[agent] for agent in self.agents], dtype=np.int32)
        angular_delta = self.turn_multipliers[action_array] * self.turn_rate

        new_heading = (state.heading + angular_delta + np.pi) % (2 * np.pi) - np.pi
        dx = self.speed * np.cos(new_heading)
        dy = self.speed * np.sin(new_heading)
        new_pos = state.pos + np.stack([dx, dy], axis=1)

        max_x = float(self.map_width - 1)
        max_y = float(self.map_height - 1)
        if self.reflect_on_bounds:
            x = new_pos[:, 0]
            y = new_pos[:, 1]

            hit_x_low = x < 0.0
            hit_x_high = x > max_x
            hit_y_low = y < 0.0
            hit_y_high = y > max_y
            hit_x = hit_x_low | hit_x_high
            hit_y = hit_y_low | hit_y_high

            x = np.where(hit_x_low, -x, x)
            x = np.where(hit_x_high, 2.0 * max_x - x, x)
            y = np.where(hit_y_low, -y, y)
            y = np.where(hit_y_high, 2.0 * max_y - y, y)

            new_pos[:, 0] = np.clip(x, 0.0, max_x)
            new_pos[:, 1] = np.clip(y, 0.0, max_y)
            new_heading = np.where(hit_x, np.pi - new_heading, new_heading)
            new_heading = np.where(hit_y, -new_heading, new_heading)
            new_heading = (new_heading + np.pi) % (2 * np.pi) - np.pi
        else:
            new_pos[:, 0] = np.clip(new_pos[:, 0], 0.0, max_x)
            new_pos[:, 1] = np.clip(new_pos[:, 1], 0.0, max_y)

        crossings = []
        for i in range(self.num_agents):
            crossings.append(self._detect_boundary_crossing(state.prev_pos[i], new_pos[i], state.step))

        active_mask = self._get_active_sample_mask(state.sample_times, state.step)
        valid_crossings = []
        for i, (crossed, point, label) in enumerate(crossings):
            if not crossed:
                valid_crossings.append(False)
                continue
            dists = np.linalg.norm(state.samples[:, :2] - point, axis=1)
            dists = np.where(active_mask, dists, np.inf)
            min_dist = float(dists.min()) if dists.size else np.inf
            is_valid = min_dist > self.exclusion_radius
            valid_crossings.append(is_valid)

        valid_crossings = np.array(valid_crossings, dtype=bool)
        new_samples = state.samples.copy()
        new_sample_times = state.sample_times.copy()
        new_sample_known = state.sample_known.copy()
        new_sample_write_idx = state.sample_write_idx
        num_new_samples = int(valid_crossings.sum())
        new_step = state.step + 1

        if self.use_sample_aging:
            write_idx = state.sample_write_idx
            for i, is_valid in enumerate(valid_crossings):
                if not is_valid:
                    continue
                idx = write_idx % self.max_samples
                new_samples[idx] = np.array([crossings[i][1][0], crossings[i][1][1], crossings[i][2]])
                new_sample_times[idx] = new_step
                new_sample_known[idx, :] = False
                new_sample_known[idx, i] = True
                write_idx += 1
            new_sample_write_idx = write_idx % self.max_samples
        else:
            write_idx = state.sample_count
            for i, is_valid in enumerate(valid_crossings):
                if not is_valid or write_idx >= self.max_samples:
                    continue
                new_samples[write_idx] = np.array([crossings[i][1][0], crossings[i][1][1], crossings[i][2]])
                new_sample_times[write_idx] = new_step
                new_sample_known[write_idx, :] = False
                new_sample_known[write_idx, i] = True
                write_idx += 1
            new_sample_write_idx = state.sample_write_idx

        new_samples_per_agent = state.samples_per_agent + valid_crossings.astype(np.int32)
        new_active_mask = self._get_active_sample_mask(new_sample_times, new_step)
        new_sample_count = int(new_active_mask.sum())

        rewards = valid_crossings.astype(np.float32) * self.r_boundary_crossing
        if self.collision_radius > 0:
            for i in range(self.num_agents):
                dists = np.linalg.norm(new_pos - new_pos[i], axis=1)
                dists[i] = np.inf
                rewards[i] += self.agent_collision_penalty * np.sum(dists < self.collision_radius)

        contam_values = np.array(
            [self._get_contamination_at(new_pos[i], new_step) for i in range(self.num_agents)],
            dtype=np.float32,
        )
        if self.binary_mode:
            new_contam_state = (contam_values >= self.binary_threshold).astype(np.float32)
            contam_changed = new_contam_state != state.prev_contam_state
            new_contam_time_counter = np.where(
                contam_changed, np.zeros_like(state.contam_time_counter), state.contam_time_counter + 1
            )
        else:
            new_contam_state = contam_values
            new_contam_time_counter = state.contam_time_counter
        new_contam_noise = self._sample_sensor_noise()
        new_pos_noise = self._sample_location_noise()
        new_heading_noise = self._sample_heading_noise()
        new_comm_mask = self._sample_comm_mask()

        # Communication-gated sample sharing: merge sample knowledge over available links.
        if self.others_all:
            comm_adj = np.ones((self.num_agents, self.num_agents), dtype=bool)
        else:
            diff = new_pos[:, None, :] - new_pos[None, :, :]
            pair_dists = np.linalg.norm(diff, axis=-1)
            within = pair_dists <= self.comm_radius
            comm_adj = within & new_comm_mask.astype(bool)
        np.fill_diagonal(comm_adj, True)
        merged_known = np.zeros_like(new_sample_known)
        for i in range(self.num_agents):
            merged_known[:, i] = np.any(new_sample_known[:, comm_adj[i]], axis=1)
        new_sample_known = merged_known

        done_flag = new_step >= self.max_steps
        done = np.full((self.num_agents,), done_flag, dtype=bool)

        self.state = GymState(
            pos=new_pos.astype(np.float32),
            heading=new_heading.astype(np.float32),
            prev_contam_state=new_contam_state,
            contam_time_counter=new_contam_time_counter.astype(np.int32),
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
            data_file_idx=self.data_file_idx,
            prev_pos=new_pos.astype(np.float32),
            init_pos=state.init_pos,
        )

        obs = self.get_obs()
        rewards_dict = {agent: float(rewards[i]) for i, agent in enumerate(self.agents)}
        dones = {agent: done_flag for agent in self.agents}
        dones["__all__"] = done_flag
        info = {
            "sample_count": np.full((self.num_agents,), new_sample_count, dtype=np.float32),
            "samples_per_agent": new_samples_per_agent.astype(np.float32),
        }
        return obs, rewards_dict, dones, info

    def get_contamination_map(self, step: int = 0):
        if self.contamination_data is None:
            return self.contamination_map
        if self.dynamic_mode:
            t_idx = self._get_dynamic_index(step)
        else:
            t_idx = 0
        return self.contamination_data[t_idx]
