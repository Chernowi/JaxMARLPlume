"""
JaxMARL package entrypoint.

Keep imports lightweight: importing `jaxmarl` should not eagerly import JAX or
all environments. Accessing `jaxmarl.make` / `jaxmarl.registered_envs` will
load `jaxmarl.registration` on demand.
"""

from __future__ import annotations

__all__ = ["make", "registered_envs"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name in {"make", "registered_envs"}:
        from .registration import make, registered_envs

        return {"make": make, "registered_envs": registered_envs}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
