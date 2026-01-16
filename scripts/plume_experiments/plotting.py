from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


_STYLE_APPLIED = False

# Plume experiments palette for paired comparisons (alternating light/dark).
# Note: user-provided "Light Pink" hex contained a non-hex character ('l'); using "#ff8ca1".
PLUME_PAIRED_PALETTE: Tuple[str, ...] = (
    "#f5bb12",  # Med Orange
    "#fddf85",  # Light Orange
    "#8fd7d7",  # Light Blue
    "#00b0be",  # Med Blue
    "#ff8ca1",  # Light Pink
    "#f45f74",  # Med Pink
    "#bdd373",  # Light Green
    "#98c127",  # Med Green
)

# Plume experiments palette for inherently separate categories/series.
PLUME_CATEGORICAL_PALETTE: Tuple[str, ...] = (
    "#59a89c",  # Teal
    "#cecece",  # Gray
    "#a559aa",  # Purple
    "#f0c571",  # Gold
    "#e02b35",  # Red
    "#3e3a54",  # Black
)

# Sequential palette for ordered sweeps (light -> dark).
PLUME_SEQUENTIAL_TEAL: Tuple[str, ...] = (
    "#b5d1ae",  # Teal 1
    "#80ae9a",  # Teal 2
    "#568b87",  # Teal 3
    "#326b77",  # Teal 4
    "#1b485e",  # Teal 5
    "#122740",  # Teal 6
)

PaletteKind = Literal["paired", "categorical", "sequential"]


def _palette(kind: PaletteKind) -> Tuple[str, ...]:
    if kind == "paired":
        return PLUME_PAIRED_PALETTE
    if kind == "categorical":
        return PLUME_CATEGORICAL_PALETTE
    if kind == "sequential":
        return PLUME_SEQUENTIAL_TEAL
    raise ValueError(f"Unknown palette kind: {kind}")


def apply_plume_plot_style() -> None:
    """Apply a consistent, publication-friendly Matplotlib style (idempotent)."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return

    for style in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        if style in plt.style.available:
            plt.style.use(style)
            break

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "grid.alpha": 0.3,
            "axes.prop_cycle": plt.cycler(color=PLUME_CATEGORICAL_PALETTE),
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fancybox": True,
            "savefig.bbox": "tight",
        }
    )
    _STYLE_APPLIED = True


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _format_value(v: float, fmt: str) -> str:
    try:
        return fmt.format(v)
    except Exception:
        return str(v)


def save_figure(
    fig: plt.Figure,
    out_path: Path,
    *,
    dpi: int = 200,
    formats: Sequence[str] = ("png",),
) -> None:
    """Save a figure to one or more formats using `out_path` as stem."""
    _ensure_dir(out_path.parent)
    stem = out_path.with_suffix("")
    for fmt in formats:
        fig.savefig(stem.with_suffix(f".{fmt}"), dpi=dpi)


def plot_compare_bar(
    *,
    labels: Iterable[str],
    values: Iterable[float],
    errors: Optional[Iterable[float]] = None,
    title: str,
    ylabel: str,
    out_path: Path,
    figsize: Tuple[float, float] = (7.5, 4.5),
    value_label_fmt: str = "{:.2f}",
    rotate_xticks: int = 20,
    formats: Sequence[str] = ("png",),
    show_error_bars: bool = True,
    zero_line: bool = False,
    palette: PaletteKind = "categorical",
    colors: Optional[Sequence[str]] = None,
) -> None:
    apply_plume_plot_style()
    labels = list(labels)
    values = np.asarray(list(values), dtype=np.float32)
    
    # Only use error bars if explicitly requested and provided
    if show_error_bars and errors is not None:
        yerr = np.asarray(list(errors), dtype=np.float32)
    else:
        yerr = None

    fig, ax = plt.subplots(figsize=figsize)
    xs = np.arange(len(labels))
    if colors is None:
        pal = _palette(palette)
        bar_colors = [pal[int(i) % len(pal)] for i in xs]
    else:
        bar_colors = colors
    bars = ax.bar(
        xs,
        values,
        yerr=yerr,
        capsize=4 if yerr is not None else 0,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=rotate_xticks, ha="right")

    if zero_line:
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.8)

    if hasattr(ax, "bar_label"):
        ax.bar_label(
            bars,
            labels=[_format_value(float(v), value_label_fmt) for v in values],
            padding=3,
            fontsize=9,
        )
    else:
        for rect, v in zip(bars, values):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height(),
                _format_value(float(v), value_label_fmt),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    y_max = float(np.max(values + (yerr if yerr is not None else 0.0)))
    y_min = float(np.min(values - (yerr if yerr is not None else 0.0)))
    pad = max(1e-3, 0.08 * (y_max - y_min if y_max != y_min else abs(y_max)))
    ax.set_ylim(y_min - pad, y_max + 3 * pad)

    fig.tight_layout()
    save_figure(fig, out_path, formats=formats)
    plt.close(fig)


def plot_compare_lines(
    *,
    x_labels: Iterable[str],
    series: Dict[str, Iterable[float]],
    errors: Optional[Dict[str, Iterable[float]]] = None,
    title: str,
    ylabel: str,
    out_path: Path,
    figsize: Tuple[float, float] = (7.5, 4.5),
    formats: Sequence[str] = ("png",),
    palette: PaletteKind = "categorical",
) -> None:
    apply_plume_plot_style()
    x_labels = list(x_labels)
    xs = np.arange(len(x_labels))

    fig, ax = plt.subplots(figsize=figsize)
    pal = _palette(palette)

    for idx, (name, ys) in enumerate(series.items()):
        ys_arr = np.asarray(list(ys), dtype=np.float32)
        if ys_arr.shape[0] != xs.shape[0]:
            raise ValueError(f"Series '{name}' has {ys_arr.shape[0]} points, expected {xs.shape[0]}.")

        yerr = None
        if errors and name in errors:
            yerr = np.asarray(list(errors[name]), dtype=np.float32)
            if yerr.shape[0] != xs.shape[0]:
                raise ValueError(
                    f"Error series '{name}' has {yerr.shape[0]} points, expected {xs.shape[0]}."
                )

        color = pal[idx % len(pal)]
        ax.errorbar(
            xs,
            ys_arr,
            yerr=yerr,
            marker="o",
            markersize=5,
            linewidth=2,
            capsize=4 if yerr is not None else 0,
            label=name,
            color=color,
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.legend()

    fig.tight_layout()
    save_figure(fig, out_path, formats=formats)
    plt.close(fig)


def plot_grouped_bar(
    *,
    x_labels: Iterable[str],
    series: Dict[str, Iterable[float]],
    title: str,
    ylabel: str,
    out_path: Path,
    figsize: Tuple[float, float] = (8.0, 4.8),
    rotate_xticks: int = 10,
    value_label_fmt: str = "{:.2f}",
    formats: Sequence[str] = ("png",),
    palette: PaletteKind = "categorical",
    colors: Optional[Sequence[str]] = None,
) -> None:
    apply_plume_plot_style()
    x_labels = list(x_labels)
    xs = np.arange(len(x_labels))

    series_items = list(series.items())
    if not series_items:
        raise ValueError("plot_grouped_bar: empty series.")

    values = [np.asarray(list(vals), dtype=np.float32) for _, vals in series_items]
    for (name, _), vals_arr in zip(series_items, values):
        if vals_arr.shape[0] != xs.shape[0]:
            raise ValueError(f"Series '{name}' has {vals_arr.shape[0]} points, expected {xs.shape[0]}.")

    fig, ax = plt.subplots(figsize=figsize)
    pal = _palette(palette)

    n_series = len(series_items)
    total_width = 0.8
    bar_width = total_width / max(1, n_series)
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * bar_width

    for idx, ((name, _), vals_arr) in enumerate(zip(series_items, values)):
        if colors is None:
            color = pal[idx % len(pal)]
        else:
            color = colors[idx % len(colors)]
        bars = ax.bar(
            xs + offsets[idx],
            vals_arr,
            width=bar_width,
            label=name,
            color=color,
            edgecolor="black",
            linewidth=0.6,
        )
        if hasattr(ax, "bar_label"):
            ax.bar_label(
                bars,
                labels=[_format_value(float(v), value_label_fmt) for v in vals_arr],
                padding=3,
                fontsize=9,
            )
        else:
            for rect, v in zip(bars, vals_arr):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    _format_value(float(v), value_label_fmt),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, rotation=rotate_xticks, ha="right")
    ax.legend()

    all_vals = np.concatenate(values, axis=0)
    y_max = float(np.max(all_vals))
    y_min = float(np.min(all_vals))
    pad = max(1e-3, 0.08 * (y_max - y_min if y_max != y_min else abs(y_max)))
    ax.set_ylim(y_min - pad, y_max + 3 * pad)

    fig.tight_layout()
    save_figure(fig, out_path, formats=formats)
    plt.close(fig)
