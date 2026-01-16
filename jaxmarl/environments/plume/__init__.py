"""
Plume environments.

Keep imports lightweight: importing this package should not eagerly import JAX.
`Plume` (JAX env) is loaded on-demand, while `PlumeGymEnv` is NumPy-only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Plume", "PlumeGymEnv"]

if TYPE_CHECKING:  # pragma: no cover
    from .plume import Plume
    from .plume_gym import PlumeGymEnv


def __getattr__(name: str):
    if name == "PlumeGymEnv":
        from .plume_gym import PlumeGymEnv

        return PlumeGymEnv
    if name == "Plume":
        from .plume import Plume

        return Plume
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
