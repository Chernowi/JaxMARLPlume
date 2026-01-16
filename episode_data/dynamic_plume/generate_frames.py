"""
Dynamic plume episode generator.

Generates time-varying contamination fields for the Plume environment using a
simple advection-diffusion model with a steady vortex current. Outputs `.npz`
files compatible with `jaxmarl.environments.plume.plume.load_contamination_data`.

This script intentionally avoids PhiFlow (not a repo dependency) and instead
uses NumPy/SciPy for speed and robustness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import convolve, map_coordinates

def load_initial_concentration(
    image_path: str | os.PathLike,
    downsample_factor: int = 1,
    invert_colors: bool = True,
) -> np.ndarray:
    """
    Loads an image, optionally downsamples it, and converts it into a
    2D numpy array representing the initial concentration.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Initial concentration source not found: {path}")

    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            if "contamination" in data:
                arr = np.asarray(data["contamination"])
            elif len(data.files) == 1:
                arr = np.asarray(data[data.files[0]])
            else:
                raise KeyError(
                    f"{path} must contain key 'contamination' (or a single array), found: {data.files}"
                )
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"{path} must be 2D (or 3D with T first). Got shape {arr.shape}")
        concentration = arr.astype(np.float32)
    else:
        img = Image.open(path).convert("L")
        if downsample_factor < 1:
            raise ValueError("downsample_factor must be >= 1")
        if downsample_factor > 1:
            original_size = img.size
            new_size = (
                max(1, original_size[0] // downsample_factor),
                max(1, original_size[1] // downsample_factor),
            )
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"Image downsampled by factor of {downsample_factor}. New size: {new_size}")
        concentration = np.asarray(img, dtype=np.float32)
        if invert_colors:
            concentration = 255.0 - concentration
        concentration /= 255.0

    concentration = np.clip(concentration, 0.0, 1.0)
    print(f"Loaded initial concentration from '{path}'. Shape: {concentration.shape}")
    return concentration


def create_initial_circle(
    shape: Tuple[int, int],
    *,
    center: Optional[Tuple[float, float]] = None,
    radius: Optional[float] = None,
    softness: float = 0.0,
) -> np.ndarray:
    """Create an initial contamination patch as a circle.

    Values are in [0, 1]. If `softness > 0`, the edge is smoothly faded out over
    `softness` pixels.
    """
    height, width = shape
    if height < 1 or width < 1:
        raise ValueError(f"Invalid shape: {shape}")

    if center is None:
        center = (height / 2.0, width / 2.0)
    if radius is None:
        radius = min(height, width) / 8.0

    radius = float(radius)
    if radius <= 0:
        raise ValueError("radius must be > 0")
    softness = float(softness)
    if softness < 0:
        raise ValueError("softness must be >= 0")

    y = np.arange(height, dtype=np.float32)
    x = np.arange(width, dtype=np.float32)
    Y, X = np.meshgrid(y, x, indexing="ij")
    dy = Y - np.float32(center[0])
    dx = X - np.float32(center[1])
    dist = np.sqrt(dx * dx + dy * dy)

    if softness == 0.0:
        patch = (dist <= radius).astype(np.float32)
    else:
        t = np.clip((dist - radius) / softness, 0.0, 1.0)
        smoothstep = t * t * (3.0 - 2.0 * t)
        patch = (1.0 - smoothstep).astype(np.float32)

    return patch


def _normalize_source_circles(
    source_circles: Optional[Sequence[Sequence[float]]],
) -> Tuple[Tuple[float, float, float], ...]:
    if not source_circles:
        return tuple()
    normalized: list[Tuple[float, float, float]] = []
    for src in source_circles:
        if len(src) != 3:
            raise ValueError(f"Each --source must be 3 floats: Y X R. Got: {src!r}")
        y, x, r = src
        y = float(y)
        x = float(x)
        r = float(r)
        if r <= 0:
            raise ValueError(f"--source radius must be > 0. Got: {r}")
        normalized.append((y, x, r))
    return tuple(normalized)


def compose_initial_concentration(
    shape: Tuple[int, int],
    *,
    base: Optional[np.ndarray] = None,
    sources_yxr: Sequence[Tuple[float, float, float]] = (),
    softness: float = 0.0,
) -> np.ndarray:
    """Compose an initial concentration map from a base field and circle sources.

    `sources_yxr` is an iterable of `(center_y, center_x, radius)` in pixel coordinates.
    """
    height, width = shape
    if height < 1 or width < 1:
        raise ValueError(f"Invalid shape: {shape}")

    if base is None:
        concentration = np.zeros((height, width), dtype=np.float32)
    else:
        concentration = np.asarray(base, dtype=np.float32)
        if concentration.shape != (height, width):
            raise ValueError(
                f"base must have shape {(height, width)}, got {concentration.shape}"
            )
        concentration = np.clip(concentration, 0.0, 1.0)

    softness = float(softness)
    if softness < 0:
        raise ValueError("softness must be >= 0")

    for y, x, r in sources_yxr:
        patch = create_initial_circle(
            (height, width),
            center=(float(y), float(x)),
            radius=float(r),
            softness=softness,
        )
        # A hard max/min between soft-edged sources creates a visible seam where the
        # dominant source switches (gradient discontinuity). Combine using a smooth
        # "union" operator that stays in [0, 1] and makes nearby sources merge:
        #   union(a, b) = 1 - (1 - a) * (1 - b)
        concentration = 1.0 - (1.0 - concentration) * (1.0 - patch)

    return np.clip(concentration, 0.0, 1.0).astype(np.float32, copy=False)


def create_vortex_velocity(
    shape: Tuple[int, int],
    center: Optional[Tuple[float, float]] = None,
    strength: float = 1.0,
    radius: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a vortex velocity field centered at the specified position.
    
    Parameters:
    - shape: tuple (height, width) of the domain
    - center: tuple (y, x) position of vortex center, defaults to domain center
    - strength: strength of the vortex rotation
    - radius: characteristic radius of the vortex, defaults to 1/4 of domain size
    
    Returns:
    - (v_x, v_y): tuple of numpy arrays with shape (H, W)
    """
    height, width = shape
    
    if center is None:
        center = (height / 2.0, width / 2.0)
    
    if radius is None:
        radius = min(height, width) / 4.0

    y = np.arange(height, dtype=np.float32)
    x = np.arange(width, dtype=np.float32)
    Y, X = np.meshgrid(y, x, indexing="ij")

    dy = Y - np.float32(center[0])
    dx = X - np.float32(center[1])
    r = np.sqrt(dx * dx + dy * dy)
    r = np.maximum(r, 1e-6)
    radius = float(radius)
    if radius <= 0:
        raise ValueError("radius must be > 0")

    # Tangential speed profile (peak near radius, exponential decay).
    v_theta = float(strength) * (r / radius) * np.exp(-r / radius)
    v_x = (-v_theta * dy / r).astype(np.float32)
    v_y = (v_theta * dx / r).astype(np.float32)
    return v_x, v_y


def create_vortex_velocity_sampled(
    shape: Tuple[int, int],
    *,
    center: Tuple[float, float],
    strength: float,
    radius: float,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute a strided vortex velocity field for fast visualization (quiver/streamplots)."""
    height, width = shape
    stride = int(max(1, stride))
    ys = np.arange(0, height, stride, dtype=np.float32)
    xs = np.arange(0, width, stride, dtype=np.float32)
    Y, X = np.meshgrid(ys, xs, indexing="ij")

    dy = Y - np.float32(center[0])
    dx = X - np.float32(center[1])
    r = np.sqrt(dx * dx + dy * dy)
    r = np.maximum(r, 1e-6)
    radius = float(radius)
    if radius <= 0:
        raise ValueError("radius must be > 0")

    v_theta = float(strength) * (r / radius) * np.exp(-r / radius)
    v_x = (-v_theta * dy / r).astype(np.float32)
    v_y = (v_theta * dx / r).astype(np.float32)
    return X, Y, v_x, v_y


LAPLACIAN_KERNEL_5PT = np.asarray([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def _frame_indices(num_steps: int, num_frames: Optional[int]) -> np.ndarray:
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    if num_frames is None:
        return np.arange(num_steps, dtype=np.int32)
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if num_frames == 1:
        return np.asarray([0], dtype=np.int32)
    if num_frames >= num_steps:
        return np.arange(num_steps, dtype=np.int32)
    return np.unique(np.round(np.linspace(0, num_steps - 1, num_frames)).astype(np.int32))


def _num_substeps(dt: float, diffusion_coefficient: float) -> int:
    if dt <= 0:
        raise ValueError("dt must be > 0")
    D = float(diffusion_coefficient)
    if D <= 0:
        return 1
    # Explicit diffusion stability (dx=1) for the 5-point Laplacian in 2D:
    # D*dt <= 1/4. Use a slightly smaller limit for safety.
    max_dt = 0.24 / D
    return max(1, int(math.ceil(dt / max_dt)))


def simulate_plume_evolution(
    initial_concentration: np.ndarray,
    vortex_params: dict,
    num_steps: int = 100,
    dt: float = 1.0,
    diffusion_coefficient: float = 0.05,
    num_frames: Optional[int] = None,
    progress: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulates plume evolution using semi-Lagrangian advection and explicit diffusion.
    
    Parameters:
    - initial_concentration: 2D numpy array of initial scalar field
    - vortex_params: dict with 'center', 'strength', 'radius' for vortex
    - num_steps: number of simulation steps
    - dt: time step size
    - diffusion_coefficient: diffusion coefficient for the scalar (explicit 5-point Laplacian)
    - num_frames: number of frames to save (None = save all steps)
    - progress: whether to show a progress bar
    
    Returns:
    - (simulation_data, frame_indices): simulation_data is (T, H, W) float32 in [0,1]
    """
    initial = np.asarray(initial_concentration, dtype=np.float32)
    if initial.ndim != 2:
        raise ValueError(f"initial_concentration must be 2D. Got shape {initial.shape}")
    initial = np.clip(initial, 0.0, 1.0)
    height, width = initial.shape

    v_x, v_y = create_vortex_velocity(
        shape=(height, width),
        center=vortex_params.get("center", None),
        strength=vortex_params.get("strength", 1.0),
        radius=vortex_params.get("radius", None),
    )

    frame_indices = _frame_indices(num_steps=num_steps, num_frames=num_frames)
    simulation_data = np.empty((int(frame_indices.size), height, width), dtype=np.float32)
    simulation_data[0] = initial

    substeps = _num_substeps(dt=dt, diffusion_coefficient=diffusion_coefficient)
    dt_sub = float(dt) / float(substeps)

    y = np.arange(height, dtype=np.float32)
    x = np.arange(width, dtype=np.float32)
    Y, X = np.meshgrid(y, x, indexing="ij")

    # Semi-Lagrangian backtrace coordinates for a steady velocity field.
    coords = np.stack([Y - v_y * dt_sub, X - v_x * dt_sub], axis=0).astype(np.float32)

    concentration = initial.copy()
    next_frame_ptr = 1
    frame_set = set(int(i) for i in frame_indices.tolist())

    iterator = range(1, num_steps)
    if progress:
        iterator = tqdm(iterator, desc="Simulating Plume Evolution", unit="step")

    for t in iterator:
        for _ in range(substeps):
            concentration = map_coordinates(
                concentration, coords, order=1, mode="nearest", prefilter=False
            ).astype(np.float32, copy=False)
            if diffusion_coefficient > 0:
                lap = convolve(concentration, LAPLACIAN_KERNEL_5PT, mode="nearest")
                concentration = concentration + (diffusion_coefficient * dt_sub) * lap
                concentration = np.clip(concentration, 0.0, 1.0, out=concentration)

        if t in frame_set:
            simulation_data[next_frame_ptr] = concentration
            next_frame_ptr += 1

    return simulation_data, frame_indices


def generate_random_vortex_position(
    shape: Tuple[int, int],
    rng: np.random.Generator,
    margin: float = 0.0,
) -> Tuple[float, float]:
    """
    Generates a random vortex position within the domain.

    Returns (y, x) in pixel coordinates.
    """
    height, width = shape
    m = float(margin)
    if m < 0:
        raise ValueError("margin must be >= 0")
    min_y, max_y = m, float(height - 1) - m
    min_x, max_x = m, float(width - 1) - m
    if max_y <= min_y or max_x <= min_x:
        raise ValueError(
            f"random_center_margin={m} is too large for domain (H={height}, W={width})"
        )
    y = float(rng.uniform(min_y, max_y))
    x = float(rng.uniform(min_x, max_x))
    return y, x


def _quantize_decimals(arr: np.ndarray, decimals: int) -> np.ndarray:
    if decimals < 0:
        raise ValueError("decimals must be >= 0")
    scale = np.float32(10 ** decimals)
    arr = np.asarray(arr, dtype=np.float32)
    return (np.round(arr * scale) / scale).astype(np.float32, copy=False)


def save_simulation_data(
    data: np.ndarray,
    filename: str | os.PathLike,
    *,
    data_key: str = "contamination",
    decimals: Optional[int] = 3,
):
    """
    Saves the simulation tensor to a compressed .npz file for fast read/write.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if decimals is not None:
        arr = _quantize_decimals(arr, int(decimals))
    np.savez_compressed(filename, **{data_key: arr})


_SIMULATION_BASENAME_RE = re.compile(r"^simulation_(\d+)")


def _extract_simulation_index(name: str) -> Optional[int]:
    match = _SIMULATION_BASENAME_RE.match(str(name))
    if match is None:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _next_simulation_index(*dirs: Path, metadata: Optional[dict] = None) -> int:
    indices: list[int] = []
    for directory in dirs:
        if not directory.exists():
            continue
        for path in directory.glob("simulation_*"):
            idx = _extract_simulation_index(path.stem)
            if idx is not None:
                indices.append(idx)

    if metadata is not None:
        episodes = metadata.get("episodes")
        if isinstance(episodes, list):
            for ep in episodes:
                if not isinstance(ep, dict):
                    continue
                idx = _extract_simulation_index(ep.get("name", ""))
                if idx is not None:
                    indices.append(idx)

    return (max(indices) + 1) if indices else 0


def plot_evolution(
    simulation_data: np.ndarray,
    num_frames: int = 4,
    frame_indices: Optional[Sequence[int] | np.ndarray] = None,
    save_path: Optional[str | os.PathLike] = None,
    show: bool = True,
):
    """
    Plots several frames from the simulation data.
    """
    import matplotlib.pyplot as plt

    num_steps = simulation_data.shape[0]

    if num_steps < num_frames:
        num_frames = num_steps

    plot_indices = np.linspace(0, num_steps - 1, num_frames, dtype=int)
    if frame_indices is not None:
        frame_indices_arr = np.asarray(frame_indices)
        if frame_indices_arr.shape[0] == num_steps:
            labels = frame_indices_arr
        else:
            labels = np.arange(num_steps)
    else:
        labels = np.arange(num_steps)
    vmin, vmax = 0, 1

    fig, axes = plt.subplots(
        1, num_frames, figsize=(max(1, num_frames) * 4, 4), constrained_layout=True
    )
    if num_frames == 1:
        axes = [axes]

    for i, step_index in enumerate(plot_indices):
        ax = axes[i]
        im = ax.imshow(simulation_data[step_index], cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(f"t = {int(labels[step_index])}")
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.04, pad=0.02, shrink=0.9)
    cbar.ax.set_ylabel("Concentration", rotation=90)
    fig.suptitle("Evolution of Plume Concentration", fontsize=14)

    if save_path:
        png_path = Path(save_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"Saved preview plot to '{png_path.resolve()}'")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_currents(
    v_x: np.ndarray,
    v_y: np.ndarray,
    center: Tuple[float, float],
    radius: float,
    save_path: str | os.PathLike,
    background: Optional[np.ndarray] = None,
    show: bool = False,
):
    """Save a quiver plot of the vortex current field."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.colors import PowerNorm

    height, width = v_x.shape

    speed = np.sqrt(v_x * v_x + v_y * v_y).astype(np.float32)
    vmax = float(np.percentile(speed, 99.5)) if speed.size else 1.0
    if vmax <= 0:
        vmax = float(np.max(speed)) if speed.size else 1.0
    vmax = max(vmax, 1e-6)

    fig, ax = plt.subplots(1, 1, figsize=(7, 6), constrained_layout=True)
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
    im = ax.imshow(speed, cmap="magma", norm=norm)

    stride = max(1, int(max(height, width) / 50))
    ys = np.arange(0, height, stride, dtype=np.float32)
    xs = np.arange(0, width, stride, dtype=np.float32)
    Xs, Ys = np.meshgrid(xs, ys)
    U = v_x[::stride, ::stride].astype(np.float32, copy=False)
    V = v_y[::stride, ::stride].astype(np.float32, copy=False)
    s = np.sqrt(U * U + V * V)
    eps = 1e-8
    # Use np.divide(where=...) to avoid evaluating invalid divisions (silences RuntimeWarning).
    U_dir = np.zeros_like(U, dtype=np.float32)
    V_dir = np.zeros_like(V, dtype=np.float32)
    np.divide(U, s, out=U_dir, where=s > eps)
    np.divide(V, s, out=V_dir, where=s > eps)
    arrow_len = float(stride) * 0.7
    ax.quiver(
        Xs,
        Ys,
        U_dir * arrow_len,
        V_dir * arrow_len,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.003,
        headwidth=3.0,
        headlength=4.0,
        headaxislength=3.5,
    )

    ax.scatter([center[1]], [center[0]], c="cyan", s=25)
    ax.add_patch(Circle((center[1], center[0]), radius, fill=False, color="cyan", linewidth=2))
    ax.set_title("Current speed (color) + direction (arrows)")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cbar.set_label("Speed (a.u.)")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved currents plot to '{save_path.resolve()}'")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _downsample_concentration(concentration: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(concentration, dtype=np.float32)
    if factor < 1:
        raise ValueError("downsample factor must be >= 1")
    arr = np.clip(np.asarray(concentration, dtype=np.float32), 0.0, 1.0)
    height, width = arr.shape
    new_size = (max(1, width // factor), max(1, height // factor))
    # Pillow >= 12 deprecates the `mode=` parameter for `Image.fromarray`.
    img = Image.fromarray((arr * 255.0).astype(np.uint8)).convert("L")
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    return (np.asarray(img, dtype=np.float32) / 255.0).astype(np.float32)


class InteractiveVortexPicker:
    def __init__(
        self,
        base_concentration: np.ndarray,
        *,
        init_mode: str = "image",
        source_circles_yxr: Sequence[Tuple[float, float, float]] = (),
        patch_softness: float = 0.0,
        dt: float,
        diffusion_coefficient: float,
        num_steps: int,
        center_yx: Optional[Tuple[float, float]] = None,
        strength: float,
        radius: float,
        preview_steps: int = 200,
        preview_frames: int = 4,
        preview_downsample: int = 4,
    ):
        self.init_mode = init_mode.strip().lower()
        if self.init_mode not in ("image", "circle"):
            raise ValueError("init_mode must be 'image' or 'circle'")

        self.patch_softness = float(patch_softness)
        self.base = np.clip(np.asarray(base_concentration, dtype=np.float32), 0.0, 1.0)
        if self.base.ndim != 2:
            raise ValueError(f"base_concentration must be 2D. Got shape {self.base.shape}")
        self.height, self.width = self.base.shape
        self.dt = float(dt)
        self.diffusion_coefficient = float(diffusion_coefficient)
        self.num_steps = int(num_steps)
        self.strength = float(strength)
        self.radius = float(radius)
        self.preview_steps = int(max(2, min(int(preview_steps), self.num_steps)))
        self.preview_frames = int(max(1, int(preview_frames)))
        self.preview_downsample = int(max(1, int(preview_downsample)))

        self.source_circles_yxr: list[Tuple[float, float, float]] = list(source_circles_yxr)
        self.selected_source_idx: Optional[int] = 0 if self.source_circles_yxr else None
        self._active_source_idx: Optional[int] = None
        self._active_source_action: Optional[str] = None  # "move" | "resize"
        self._active_source_offset_yx: Optional[Tuple[float, float]] = None
        self._new_source_default_radius = float(min(self.height, self.width) / 8.0)
        self._new_source_was_added = False

        self.center_yx: Tuple[float, float] = (
            (float(center_yx[0]), float(center_yx[1]))
            if center_yx is not None
            else (self.height / 2.0, self.width / 2.0)
        )
        self.accepted = False

        self._fig = None
        self._ax_map = None
        self._ax_currents = None
        self._frame_axes: list = []
        self._frame_images: list = []
        self._map_image = None
        self._vortex_circle = None
        self._center_artist = None
        self._source_circles: list = []
        self._source_center_artists: list = []
        self._click_target = "vortex"
        self._mode_radio = None
        self._center_y_slider = None
        self._center_x_slider = None

    def show(
        self,
    ) -> Tuple[
        bool,
        Tuple[Tuple[float, float, float], ...],
        Tuple[float, float],
        float,
        float,
    ]:
        import matplotlib.pyplot as plt

        self._build_ui()
        self._update_overlays()
        self._update_currents_plot()
        plt.show()
        return (
            self.accepted,
            tuple(self.source_circles_yxr),
            self.center_yx,
            self.radius,
            self.strength,
        )

    def _build_ui(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, Slider

        self._fig = plt.figure(figsize=(14, 8))
        try:
            self._fig.canvas.manager.set_window_title("Vortex picker")
        except Exception:
            pass
        gs = self._fig.add_gridspec(2, 4, height_ratios=[1.2, 1.0])

        self._ax_map = self._fig.add_subplot(gs[0, :2])
        self._ax_currents = self._fig.add_subplot(gs[0, 2:])
        self._frame_axes = [self._fig.add_subplot(gs[1, i]) for i in range(4)]

        cmap = "gray" if self.init_mode == "image" else "gray"
        self._map_image = self._ax_map.imshow(self.base, cmap=cmap, vmin=0, vmax=1)
        self._ax_map.set_title(
            "Mode vortex: click to set center | Mode sources: click empty to add, drag to move/resize, right-click/delete to remove"
            "\n(use center sliders for outside-map vortex placement)"
        )
        self._ax_map.set_xticks([])
        self._ax_map.set_yticks([])

        ax_radio = self._fig.add_axes([0.01, 0.80, 0.12, 0.10])
        self._mode_radio = RadioButtons(ax_radio, ("vortex", "sources"), active=0)
        self._mode_radio.on_clicked(self._on_mode_change)

        for ax in self._frame_axes:
            ax.set_xticks([])
            ax.set_yticks([])

        zeros = np.zeros(
            (
                max(2, self.height // self.preview_downsample),
                max(2, self.width // self.preview_downsample),
            ),
            dtype=np.float32,
        )
        self._frame_images = [
            ax.imshow(zeros, cmap="viridis", vmin=0, vmax=1) for ax in self._frame_axes
        ]

        self._fig.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self._fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self._fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self._fig.canvas.mpl_connect("key_press_event", self._on_key_press)

        slider_h = 0.03
        # Vortex center sliders (allow outside-map placement).
        ax_center_y = self._fig.add_axes([0.10, 0.15, 0.35, slider_h])
        ax_center_x = self._fig.add_axes([0.55, 0.15, 0.35, slider_h])
        y_min, y_max = -0.5 * float(self.height), 1.5 * float(self.height)
        x_min, x_max = -0.5 * float(self.width), 1.5 * float(self.width)
        self._center_y_slider = Slider(
            ax=ax_center_y,
            label="vortex center y",
            valmin=y_min,
            valmax=y_max,
            valinit=float(self.center_yx[0]),
        )
        self._center_x_slider = Slider(
            ax=ax_center_x,
            label="vortex center x",
            valmin=x_min,
            valmax=x_max,
            valinit=float(self.center_yx[1]),
        )
        self._center_y_slider.on_changed(self._on_center_y_change)
        self._center_x_slider.on_changed(self._on_center_x_change)

        ax_radius = self._fig.add_axes([0.10, 0.06, 0.35, slider_h])
        ax_strength = self._fig.add_axes([0.55, 0.06, 0.35, slider_h])

        r_max = float(min(self.height, self.width))
        self._radius_slider = Slider(
            ax=ax_radius,
            label="radius",
            valmin=1.0,
            valmax=max(2.0, r_max),
            valinit=float(self.radius),
        )
        self._strength_slider = Slider(
            ax=ax_strength,
            label="strength",
            valmin=0.0,
            valmax=max(50.0, float(self.strength) * 3.0),
            valinit=float(self.strength),
        )
        self._radius_slider.on_changed(self._on_radius_change)
        self._strength_slider.on_changed(self._on_strength_change)

        ax_preview = self._fig.add_axes([0.10, 0.01, 0.15, 0.04])
        ax_generate = self._fig.add_axes([0.27, 0.01, 0.15, 0.04])
        ax_cancel = self._fig.add_axes([0.44, 0.01, 0.15, 0.04])
        self._btn_preview = Button(ax_preview, "Preview")
        self._btn_generate = Button(ax_generate, "Use & Generate")
        self._btn_cancel = Button(ax_cancel, "Cancel")
        self._btn_preview.on_clicked(self._on_preview)
        self._btn_generate.on_clicked(self._on_accept)
        self._btn_cancel.on_clicked(self._on_cancel)

    def _hit_test_source(self, *, y: float, x: float) -> Optional[Tuple[int, str]]:
        """Return (index, action) for the closest source under the cursor."""
        if not self.source_circles_yxr:
            return None

        best_resize_idx: Optional[int] = None
        best_resize_metric = float("inf")
        best_move_idx: Optional[int] = None
        best_move_metric = float("inf")

        for idx, (sy, sx, r) in enumerate(self.source_circles_yxr):
            d = float(math.hypot(x - sx, y - sy))
            tol = max(6.0, min(20.0, 0.05 * float(r)))
            edge_dist = abs(d - float(r))
            if edge_dist <= tol:
                if edge_dist < best_resize_metric:
                    best_resize_metric = edge_dist
                    best_resize_idx = idx
            elif d <= float(r):
                if d < best_move_metric:
                    best_move_metric = d
                    best_move_idx = idx

        if best_resize_idx is not None:
            return best_resize_idx, "resize"
        if best_move_idx is not None:
            return best_move_idx, "move"
        return None

    def _delete_source(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.source_circles_yxr):
            return
        del self.source_circles_yxr[idx]
        self._active_source_idx = None
        self._active_source_action = None
        self._active_source_offset_yx = None
        self._new_source_was_added = False
        if not self.source_circles_yxr:
            self.selected_source_idx = None
        else:
            self.selected_source_idx = min(idx, len(self.source_circles_yxr) - 1)

    def _on_mouse_press(self, event):
        if event.inaxes != self._ax_map:
            return
        if event.xdata is None or event.ydata is None:
            return

        y = float(event.ydata)
        x = float(event.xdata)

        if self._click_target == "vortex":
            # Keep sliders as source of truth so user can later move outside-map.
            if self._center_y_slider is not None and self._center_x_slider is not None:
                self._center_y_slider.set_val(y)
                self._center_x_slider.set_val(x)
            else:
                self.center_yx = (y, x)
                self._update_overlays()
                self._update_currents_plot()
            if self._fig is not None:
                self._fig.canvas.draw_idle()
            return

        if self._click_target != "sources":
            return

        if event.button == 3:
            hit = self._hit_test_source(y=y, x=x)
            if hit is not None:
                idx, _action = hit
                self._delete_source(idx)
                self._update_overlays()
                if self._fig is not None:
                    self._fig.canvas.draw_idle()
            return

        if event.button != 1:
            return

        hit = self._hit_test_source(y=y, x=x)
        if hit is None:
            # Create a new source and enter radius-resize mode.
            self.source_circles_yxr.append((y, x, 1.0))
            self.selected_source_idx = len(self.source_circles_yxr) - 1
            self._active_source_idx = self.selected_source_idx
            self._active_source_action = "resize"
            self._active_source_offset_yx = None
            self._new_source_was_added = True
            self._update_overlays()
            if self._fig is not None:
                self._fig.canvas.draw_idle()
            return

        idx, action = hit
        self.selected_source_idx = idx
        self._active_source_idx = idx
        self._active_source_action = action
        self._new_source_was_added = False
        if action == "move":
            sy, sx, _r = self.source_circles_yxr[idx]
            self._active_source_offset_yx = (float(sy) - y, float(sx) - x)
        else:
            self._active_source_offset_yx = None
        self._update_overlays()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_mouse_move(self, event):
        if self._click_target != "sources":
            return
        if self._active_source_idx is None or self._active_source_action is None:
            return
        if event.inaxes != self._ax_map:
            return
        if event.xdata is None or event.ydata is None:
            return

        y = float(event.ydata)
        x = float(event.xdata)
        idx = int(self._active_source_idx)

        if idx < 0 or idx >= len(self.source_circles_yxr):
            return

        sy, sx, r = self.source_circles_yxr[idx]

        if self._active_source_action == "move":
            off_y, off_x = self._active_source_offset_yx or (0.0, 0.0)
            self.source_circles_yxr[idx] = (y + float(off_y), x + float(off_x), float(r))
        elif self._active_source_action == "resize":
            new_r = max(1.0, float(math.hypot(x - float(sx), y - float(sy))))
            self.source_circles_yxr[idx] = (float(sy), float(sx), float(new_r))

        self._update_overlays()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_mouse_release(self, _event):
        if self._active_source_idx is None:
            return

        idx = int(self._active_source_idx)
        self._active_source_idx = None
        self._active_source_action = None
        self._active_source_offset_yx = None

        if self._new_source_was_added and 0 <= idx < len(self.source_circles_yxr):
            sy, sx, r = self.source_circles_yxr[idx]
            if float(r) < 2.5:
                self.source_circles_yxr[idx] = (float(sy), float(sx), self._new_source_default_radius)
            self._new_source_was_added = False
            self._update_overlays()

        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_key_press(self, event):
        key = str(getattr(event, "key", "") or "").strip().lower()
        if key in ("delete", "backspace"):
            if self.selected_source_idx is None:
                return
            self._delete_source(int(self.selected_source_idx))
            self._update_overlays()
            if self._fig is not None:
                self._fig.canvas.draw_idle()
        elif key == "escape":
            self._active_source_idx = None
            self._active_source_action = None
            self._active_source_offset_yx = None
            self._new_source_was_added = False

    def _on_center_y_change(self, value):
        self.center_yx = (float(value), float(self.center_yx[1]))
        self._update_overlays()
        self._update_currents_plot()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_center_x_change(self, value):
        self.center_yx = (float(self.center_yx[0]), float(value))
        self._update_overlays()
        self._update_currents_plot()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_mode_change(self, label):
        self._click_target = str(label).strip().lower()
        self._active_source_idx = None
        self._active_source_action = None
        self._active_source_offset_yx = None
        self._new_source_was_added = False
        self._update_overlays()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_radius_change(self, value):
        self.radius = float(value)
        self._update_overlays()
        self._update_currents_plot()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_strength_change(self, value):
        self.strength = float(value)
        self._update_currents_plot()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_preview(self, _event):
        self._run_preview()
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_accept(self, _event):
        import matplotlib.pyplot as plt

        self.accepted = True
        if self._fig is not None:
            plt.close(self._fig)

    def _on_cancel(self, _event):
        import matplotlib.pyplot as plt

        self.accepted = False
        if self._fig is not None:
            plt.close(self._fig)

    def _update_overlays(self):
        from matplotlib.patches import Circle

        if self._ax_map is None:
            return
        x = self.center_yx[1]
        y = self.center_yx[0]
        if self._vortex_circle is None:
            self._vortex_circle = Circle(
                (x, y), self.radius, fill=False, color="red", linewidth=2, zorder=3
            )
            self._ax_map.add_patch(self._vortex_circle)
        else:
            self._vortex_circle.center = (x, y)
            self._vortex_circle.radius = self.radius

        if self._center_artist is None:
            (self._center_artist,) = self._ax_map.plot(
                [x], [y], marker="x", color="red", markersize=10, zorder=4
            )
        else:
            self._center_artist.set_data([x], [y])

        num_sources = len(self.source_circles_yxr)
        for artist in self._source_circles[num_sources:]:
            try:
                artist.remove()
            except Exception:
                pass
        for artist in self._source_center_artists[num_sources:]:
            try:
                artist.remove()
            except Exception:
                pass
        self._source_circles = self._source_circles[:num_sources]
        self._source_center_artists = self._source_center_artists[:num_sources]

        for idx, (sy, sx, r) in enumerate(self.source_circles_yxr):
            selected = self.selected_source_idx == idx
            edge_color = "yellow" if selected else "lime"
            alpha = 0.25 if selected else 0.15
            linewidth = 2.5 if selected else 2.0
            zorder = 2.2 if selected else 2.0

            if idx >= len(self._source_circles):
                circle = Circle(
                    (float(sx), float(sy)),
                    float(r),
                    fill=True,
                    facecolor="lime",
                    edgecolor=edge_color,
                    alpha=alpha,
                    linewidth=linewidth,
                    zorder=zorder,
                )
                self._ax_map.add_patch(circle)
                self._source_circles.append(circle)
                (center_artist,) = self._ax_map.plot(
                    [float(sx)],
                    [float(sy)],
                    marker="+",
                    color=edge_color,
                    markersize=10,
                    zorder=zorder + 0.1,
                )
                self._source_center_artists.append(center_artist)
            else:
                circle = self._source_circles[idx]
                circle.center = (float(sx), float(sy))
                circle.radius = float(r)
                circle.set_edgecolor(edge_color)
                circle.set_alpha(alpha)
                circle.set_linewidth(linewidth)
                circle.set_zorder(zorder)

                center_artist = self._source_center_artists[idx]
                center_artist.set_data([float(sx)], [float(sy)])
                center_artist.set_color(edge_color)
                center_artist.set_zorder(zorder + 0.1)

    def _update_currents_plot(self):
        from matplotlib.patches import Circle

        if self._ax_currents is None:
            return
        from matplotlib.colors import PowerNorm

        self._ax_currents.clear()
        self._ax_currents.set_title("Currents (preview)")
        stride = max(1, int(max(self.height, self.width) / 40))
        Xs, Ys, U, V = create_vortex_velocity_sampled(
            (self.height, self.width),
            center=self.center_yx,
            strength=self.strength,
            radius=self.radius,
            stride=stride,
        )
        speed = np.sqrt(U * U + V * V)
        vmax = float(np.percentile(speed, 99.5)) if speed.size else 1.0
        vmax = max(vmax, 1e-6)
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
        self._ax_currents.imshow(
            speed,
            cmap="magma",
            norm=norm,
            extent=[0, self.width, self.height, 0],
            interpolation="bilinear",
        )

        s = speed
        eps = 1e-8
        U_dir = np.zeros_like(U, dtype=np.float32)
        V_dir = np.zeros_like(V, dtype=np.float32)
        np.divide(U, s, out=U_dir, where=s > eps)
        np.divide(V, s, out=V_dir, where=s > eps)
        arrow_len = float(stride) * 0.7
        self._ax_currents.quiver(
            Xs,
            Ys,
            U_dir * arrow_len,
            V_dir * arrow_len,
            color="white",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.003,
        )

        self._ax_currents.scatter([self.center_yx[1]], [self.center_yx[0]], c="cyan", s=25)
        self._ax_currents.add_patch(
            Circle((self.center_yx[1], self.center_yx[0]), self.radius, fill=False, color="cyan", linewidth=2)
        )
        self._ax_currents.set_xlim(0, self.width)
        self._ax_currents.set_ylim(self.height, 0)
        self._ax_currents.set_aspect("equal")
        self._ax_currents.set_xticks([])
        self._ax_currents.set_yticks([])

    def _run_preview(self):
        # The preview may be downsampled for speed. Adjust parameters so the dynamics
        # are approximately consistent with the full-resolution simulation:
        # - one preview pixel spans `ds` full-res pixels, so velocities (px/step) scale as 1/ds
        # - diffusion scales as 1/ds^2 because the Laplacian scales with 1/dx^2
        ds = float(self.preview_downsample)
        base_preview = _downsample_concentration(self.base, int(ds))
        sources_preview = tuple(
            (float(y) / ds, float(x) / ds, float(r) / ds) for y, x, r in self.source_circles_yxr
        )
        softness_preview = self.patch_softness / ds if self.patch_softness > 0 else 0.0
        preview_initial = compose_initial_concentration(
            base_preview.shape,
            base=base_preview,
            sources_yxr=sources_preview,
            softness=softness_preview,
        )
        center_preview = (self.center_yx[0] / ds, self.center_yx[1] / ds)
        radius_preview = max(1.0, self.radius / ds)
        strength_preview = self.strength / ds
        diffusion_preview = self.diffusion_coefficient / (ds * ds)

        sim_data, frame_indices = simulate_plume_evolution(
            initial_concentration=preview_initial,
            vortex_params={
                "center": center_preview,
                "strength": strength_preview,
                "radius": radius_preview,
            },
            num_steps=self.preview_steps,
            dt=self.dt,
            diffusion_coefficient=diffusion_preview,
            num_frames=self.preview_frames,
            progress=False,
        )

        for ax, im, frame, t in zip(self._frame_axes, self._frame_images, sim_data, frame_indices):
            im.set_data(frame)
            ax.set_title(f"t={int(t)}")


@dataclass(frozen=True)
class SimulationConfig:
    init_mode: str
    image_path: str
    map_width: int
    map_height: int
    output_dir: str
    plots_dir: str
    currents_dir: str
    num_simulations: int
    num_steps: int
    num_frames: Optional[int]
    downsample_factor: int
    dt: float
    diffusion_coefficient: float
    vortex_strength: float
    vortex_radius: Optional[float]
    seed: int
    random_center_margin: float
    source_circles_yxr: Tuple[Tuple[float, float, float], ...]
    patch_center_yx: Optional[Tuple[float, float]]
    patch_radius: Optional[float]
    patch_softness: float
    interactive: bool
    center_yx: Optional[Tuple[float, float]]
    preview_steps: int
    preview_frames: int
    preview_downsample: int
    contamination_decimals: Optional[int]


def _parse_args(argv: Optional[Sequence[str]] = None) -> SimulationConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init",
        dest="init_mode",
        choices=("image", "circle"),
        default="image",
        help="Initial contamination source: an image/.npz map, or generated circle patch(es).",
    )
    parser.add_argument(
        "--image",
        dest="image_path",
        default="episode_data/plume/easy_env.jpg",
        help="Path to initial contamination image/.npz (used when --init=image).",
    )
    parser.add_argument(
        "--map-width",
        type=int,
        default=600,
        help="Simulation width in pixels (used when --init=circle).",
    )
    parser.add_argument(
        "--map-height",
        type=int,
        default=450,
        help="Simulation height in pixels (used when --init=circle).",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default="episode_data/dynamic_plume/dynamic_multi_source_simulations",
    )
    parser.add_argument(
        "--plots-dir", dest="plots_dir", default="episode_data/dynamic_plume/dynamic_multi_source_plots"
    )
    parser.add_argument(
        "--currents-dir",
        dest="currents_dir",
        default="episode_data/dynamic_plume/dynamic_multi_source_currents",
    )
    parser.add_argument("--num-simulations", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--downsample-factor", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--diffusion", dest="diffusion_coefficient", type=float, default=3.0)
    parser.add_argument("--vortex-strength", type=float, default=20.0)
    parser.add_argument("--vortex-radius", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-center-margin", type=float, default=0.0)
    parser.add_argument("--center", nargs=2, type=float, metavar=("Y", "X"))
    parser.add_argument(
        "--source",
        dest="source_circles",
        action="append",
        nargs=3,
        type=float,
        metavar=("Y", "X", "R"),
        help="Add a circular contamination source (repeatable).",
    )
    parser.add_argument(
        "--patch-center",
        nargs=2,
        type=float,
        metavar=("Y", "X"),
        help="Legacy alias for a single --source circle center.",
    )
    parser.add_argument("--patch-radius", type=float, default=None, help="Legacy alias for a single --source radius.")
    parser.add_argument("--patch-softness", type=float, default=100.0)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--preview-steps", type=int, default=200)
    parser.add_argument("--preview-frames", type=int, default=4)
    parser.add_argument("--preview-downsample", type=int, default=4)
    parser.add_argument(
        "--contamination-decimals",
        type=int,
        default=3,
        help="Quantize saved contamination values to this many decimals (use -1 to disable).",
    )

    args = parser.parse_args(argv)
    contamination_decimals = int(args.contamination_decimals)
    if contamination_decimals < 0:
        contamination_decimals = None
    return SimulationConfig(
        init_mode=str(args.init_mode),
        image_path=str(args.image_path),
        map_width=int(args.map_width),
        map_height=int(args.map_height),
        output_dir=str(args.output_dir),
        plots_dir=str(args.plots_dir),
        currents_dir=str(args.currents_dir),
        num_simulations=int(args.num_simulations),
        num_steps=int(args.num_steps),
        num_frames=int(args.num_frames) if args.num_frames is not None else None,
        downsample_factor=int(args.downsample_factor),
        dt=float(args.dt),
        diffusion_coefficient=float(args.diffusion_coefficient),
        vortex_strength=float(args.vortex_strength),
        vortex_radius=float(args.vortex_radius) if args.vortex_radius is not None else None,
        seed=int(args.seed),
        random_center_margin=float(args.random_center_margin),
        source_circles_yxr=_normalize_source_circles(args.source_circles),
        patch_center_yx=(
            (float(args.patch_center[0]), float(args.patch_center[1]))
            if args.patch_center is not None
            else None
        ),
        patch_radius=float(args.patch_radius) if args.patch_radius is not None else None,
        patch_softness=float(args.patch_softness),
        interactive=bool(args.interactive),
        center_yx=(float(args.center[0]), float(args.center[1])) if args.center is not None else None,
        preview_steps=int(args.preview_steps),
        preview_frames=int(args.preview_frames),
        preview_downsample=int(args.preview_downsample),
        contamination_decimals=contamination_decimals,
    )


def _configure_matplotlib_backend(*, interactive: bool) -> None:
    """Use a safe backend for headless generation (keeps UI working with --interactive)."""
    if interactive:
        return
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = _parse_args(argv)
    _configure_matplotlib_backend(interactive=cfg.interactive)
    rng = np.random.default_rng(cfg.seed)

    if cfg.init_mode == "image":
        base_conc = load_initial_concentration(
            cfg.image_path, downsample_factor=cfg.downsample_factor
        )
        height, width = base_conc.shape
    elif cfg.init_mode == "circle":
        if cfg.downsample_factor != 1:
            raise ValueError("--downsample-factor is only supported for --init=image")
        height, width = int(cfg.map_height), int(cfg.map_width)
        base_conc = np.zeros((height, width), dtype=np.float32)
    else:
        raise ValueError(f"Unknown init_mode: {cfg.init_mode!r}")

    source_circles = list(cfg.source_circles_yxr)
    if cfg.patch_softness < 0:
        raise ValueError("--patch-softness must be >= 0")

    if not source_circles and (cfg.patch_center_yx is not None or cfg.patch_radius is not None):
        # Backwards-compatible alias: treat `--patch-*` as a single source circle.
        default_center = (height / 2.0, width / 2.0)
        default_radius = min(height, width) / 8.0
        center = cfg.patch_center_yx if cfg.patch_center_yx is not None else default_center
        radius = cfg.patch_radius if cfg.patch_radius is not None else default_radius
        source_circles = [(float(center[0]), float(center[1]), float(radius))]

    if cfg.init_mode == "circle" and not source_circles:
        # Default single source in circle-init mode.
        source_circles = [(float(height) / 2.0, float(width) / 2.0, float(min(height, width) / 8.0))]

    patch_center_yx: Optional[Tuple[float, float]] = None
    patch_radius: Optional[float] = None
    if source_circles:
        patch_center_yx = (float(source_circles[0][0]), float(source_circles[0][1]))
        patch_radius = float(source_circles[0][2])

    cfg = replace(
        cfg,
        source_circles_yxr=tuple((float(y), float(x), float(r)) for y, x, r in source_circles),
        patch_center_yx=patch_center_yx,
        patch_radius=patch_radius,
    )

    initial_conc = compose_initial_concentration(
        (height, width),
        base=base_conc,
        sources_yxr=cfg.source_circles_yxr,
        softness=cfg.patch_softness,
    )

    if cfg.interactive:
        picker = InteractiveVortexPicker(
            base_concentration=base_conc,
            init_mode=cfg.init_mode,
            source_circles_yxr=cfg.source_circles_yxr,
            patch_softness=cfg.patch_softness,
            dt=cfg.dt,
            diffusion_coefficient=cfg.diffusion_coefficient,
            num_steps=cfg.num_steps,
            center_yx=cfg.center_yx,
            strength=cfg.vortex_strength,
            radius=cfg.vortex_radius if cfg.vortex_radius is not None else min(height, width) / 4.0,
            preview_steps=cfg.preview_steps,
            preview_frames=cfg.preview_frames,
            preview_downsample=cfg.preview_downsample,
        )
        accepted, source_circles_yxr, center_yx, radius, strength = picker.show()
        if not accepted:
            print("Canceled.")
            return 1

        patch_center_yx = None
        patch_radius = None
        if source_circles_yxr:
            patch_center_yx = (float(source_circles_yxr[0][0]), float(source_circles_yxr[0][1]))
            patch_radius = float(source_circles_yxr[0][2])

        cfg = replace(
            cfg,
            center_yx=center_yx,
            vortex_radius=float(radius),
            vortex_strength=float(strength),
            source_circles_yxr=tuple(source_circles_yxr),
            patch_center_yx=patch_center_yx,
            patch_radius=patch_radius,
        )

        initial_conc = compose_initial_concentration(
            (height, width),
            base=base_conc,
            sources_yxr=cfg.source_circles_yxr,
            softness=cfg.patch_softness,
        )

    out_dir = Path(cfg.output_dir)
    plots_dir = Path(cfg.plots_dir)
    currents_dir = Path(cfg.currents_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    currents_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text())
            if not isinstance(metadata, dict):
                raise TypeError("metadata.json must contain a JSON object")
        except Exception as exc:
            print(f"Warning: failed to read existing metadata at '{meta_path}': {exc}")
            metadata = {"config": asdict(cfg), "episodes": []}
    else:
        metadata = {"config": asdict(cfg), "episodes": []}
    metadata["config"] = asdict(cfg)
    if not isinstance(metadata.get("episodes"), list):
        metadata["episodes"] = []

    print("=" * 70)
    print(f"Generating {cfg.num_simulations} simulations (H={height}, W={width})")
    print(f"num_steps={cfg.num_steps} dt={cfg.dt} diffusion={cfg.diffusion_coefficient}")
    print(f"num_frames={cfg.num_frames if cfg.num_frames is not None else 'all'}")
    print(f"output_dir={out_dir.resolve()}")
    print("=" * 70)

    start_idx = _next_simulation_index(out_dir, plots_dir, currents_dir, metadata=metadata)
    for sim_idx in range(cfg.num_simulations):
        vortex_center = (
            cfg.center_yx
            if cfg.center_yx is not None
            else generate_random_vortex_position(
                shape=(height, width), rng=rng, margin=cfg.random_center_margin
            )
        )
        vortex_params = {
            "center": vortex_center,
            "strength": cfg.vortex_strength,
            "radius": cfg.vortex_radius if cfg.vortex_radius is not None else min(height, width) / 4.0,
        }

        sim_data, frame_indices = simulate_plume_evolution(
            initial_concentration=initial_conc,
            vortex_params=vortex_params,
            num_steps=cfg.num_steps,
            dt=cfg.dt,
            diffusion_coefficient=cfg.diffusion_coefficient,
            num_frames=cfg.num_frames,
            progress=True,
        )

        sim_number = start_idx + sim_idx
        sim_name = f"simulation_{sim_number:03d}"
        sim_path = out_dir / f"{sim_name}.npz"
        save_simulation_data(
            sim_data,
            sim_path,
            data_key="contamination",
            decimals=cfg.contamination_decimals,
        )

        preview_path = plots_dir / f"{sim_name}.png"
        plot_evolution(
            sim_data, num_frames=4, frame_indices=frame_indices, save_path=preview_path, show=False
        )

        v_x, v_y = create_vortex_velocity(
            shape=(height, width),
            center=vortex_center,
            strength=cfg.vortex_strength,
            radius=vortex_params["radius"],
        )
        currents_path = currents_dir / f"{sim_name}_currents.png"
        plot_currents(
            v_x=v_x,
            v_y=v_y,
            center=vortex_center,
            radius=float(vortex_params["radius"]),
            save_path=currents_path,
            show=False,
        )

        metadata["episodes"].append(
            {
                "name": sim_name,
                "file": str(sim_path),
                "center_yx": [float(vortex_center[0]), float(vortex_center[1])],
                "strength": float(cfg.vortex_strength),
                "radius": float(vortex_params["radius"]),
                "frame_indices": frame_indices.astype(int).tolist(),
            }
        )
        meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Saved metadata to '{meta_path.resolve()}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
