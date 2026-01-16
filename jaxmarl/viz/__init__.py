"""
Visualization helpers.

Note: importing `jaxmarl.viz` should not require JAX. Some visualizers (e.g.
`Visualizer` / `SMAXVisualizer`) depend on JAX, while `PlumeVisualizer` does not.
We therefore lazily import the JAX-based visualizers on attribute access.
"""

from .plume_visualizer import PlumeVisualizer

__all__ = ["PlumeVisualizer", "Visualizer", "SMAXVisualizer"]


def __getattr__(name: str):
    if name in {"Visualizer", "SMAXVisualizer"}:
        from .visualizer import SMAXVisualizer, Visualizer

        return {"Visualizer": Visualizer, "SMAXVisualizer": SMAXVisualizer}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
