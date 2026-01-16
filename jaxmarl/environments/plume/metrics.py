from __future__ import annotations

from typing import Any, Tuple

import jax
import jax.numpy as jnp


def boundary_distance_pixels(plume_env: Any, env_state: Any) -> jnp.ndarray:
    """Approximate per-agent distance to the contamination boundary (pixels).

    Uses a local level-set approximation: |c - thr| / ||∇c|| with central differences.
    Works for both static and dynamic contamination fields.

    Args:
        plume_env: `jaxmarl.environments.plume.plume.Plume` (or compatible object).
        env_state: Plume env state; supports batched states with `pos.shape == (B, A, 2)`.

    Returns:
        Array of shape (B, A) (or (A,) for unbatched states) with distances in pixels.
    """
    pos = env_state.pos
    unbatched = pos.ndim == 2
    if unbatched:
        pos = pos[None, ...]

    step = jnp.asarray(env_state.step)
    if step.ndim == 0:
        step = step[None]
    data_file_idx = jnp.asarray(env_state.data_file_idx)
    if data_file_idx.ndim == 0:
        data_file_idx = data_file_idx[None]

    x = jnp.clip(jnp.round(pos[..., 0]).astype(jnp.int32), 0, int(plume_env.map_width) - 1)
    y = jnp.clip(jnp.round(pos[..., 1]).astype(jnp.int32), 0, int(plume_env.map_height) - 1)

    if bool(getattr(plume_env, "dynamic_mode", False)):
        lengths = plume_env.data_lengths[data_file_idx]
        step_i32 = step.astype(jnp.int32)
        if bool(getattr(plume_env, "data_loop", True)):
            t_idx = jnp.mod(step_i32, lengths)
        else:
            t_idx = jnp.minimum(step_i32, lengths - 1)
    else:
        t_idx = jnp.zeros_like(data_file_idx)

    frames = plume_env.contamination_data[data_file_idx, t_idx]  # (B, H, W)

    x_p1 = jnp.clip(x + 1, 0, int(plume_env.map_width) - 1)
    x_m1 = jnp.clip(x - 1, 0, int(plume_env.map_width) - 1)
    y_p1 = jnp.clip(y + 1, 0, int(plume_env.map_height) - 1)
    y_m1 = jnp.clip(y - 1, 0, int(plume_env.map_height) - 1)

    def gather(frame, yy, xx):
        return frame[yy, xx]

    contam = jax.vmap(gather)(frames, y, x)
    c_xp = jax.vmap(gather)(frames, y, x_p1)
    c_xm = jax.vmap(gather)(frames, y, x_m1)
    c_yp = jax.vmap(gather)(frames, y_p1, x)
    c_ym = jax.vmap(gather)(frames, y_m1, x)

    gx = (c_xp - c_xm) * 0.5
    gy = (c_yp - c_ym) * 0.5
    grad = jnp.sqrt(gx * gx + gy * gy) + 1e-6

    thr = (
        float(plume_env.boundary_threshold)
        if bool(getattr(plume_env, "continuous_mode", True))
        else float(plume_env.binary_threshold)
    )
    dist = jnp.abs(contam - thr) / grad
    max_dist = float(max(int(plume_env.map_width), int(plume_env.map_height)))
    dist = jnp.clip(dist, 0.0, max_dist)
    if unbatched:
        return dist[0]
    return dist


def collision_counts(plume_env: Any, env_state: Any) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return (agent-agent collisions, placeholder zeros) per environment step.

    Both outputs are shape (B,), counting unique collision events at the step.
    The second output is kept for backwards compatibility (boats have been removed).
    """
    pos = env_state.pos
    unbatched = pos.ndim == 2
    if unbatched:
        pos = pos[None, ...]

    radius = float(getattr(plume_env, "collision_radius", 0.0))
    if radius <= 0.0:
        zeros = jnp.zeros((pos.shape[0],), dtype=jnp.int32)
        return zeros, zeros

    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dists = jnp.linalg.norm(diff, axis=-1)
    mask = jnp.triu(jnp.ones((pos.shape[1], pos.shape[1]), dtype=jnp.bool_), 1)
    aa = jnp.sum(jnp.logical_and(dists < radius, mask[None, :, :]), axis=(1, 2)).astype(jnp.int32)

    return aa, jnp.zeros_like(aa)
