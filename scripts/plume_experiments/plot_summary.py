from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from scripts.plume_experiments.plotting import plot_compare_bar, plot_compare_lines, plot_grouped_bar

COMM_RADIUS_SHORT = 250
COMM_RADIUS_MEDIUM = 500
COMM_RADIUS_LONG = 2000

COMM_LOSS_SMALL = 0.1
COMM_LOSS_MEDIUM = 0.3
COMM_LOSS_LARGE = 0.5


def _read_summary(metrics_json: Path) -> Dict[str, Any]:
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    return payload["summary"]


def _load_summary(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return _read_summary(path)
    except Exception as e:
        print(f"Warning: failed to read {path}: {e}")
        return None


def _as_formats(raw: str) -> Tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(dict.fromkeys(parts)) or ("png",)


def _as_only(raw: Optional[str]) -> Optional[Tuple[str, ...]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    return tuple(dict.fromkeys(parts))


def _pct_delta(transfer: float, baseline: float, *, eps: float = 1e-8) -> float:
    denom = abs(baseline)
    if denom < eps:
        return 0.0
    return 100.0 * (transfer - baseline) / (denom + eps)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate plume experiment comparison plots from saved evaluation outputs."
    )
    parser.add_argument("--run-name", type=str, default="full_run", help="Run folder name")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset to generate (e.g., exp07,exp08). Default: all plots.",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="png",
        help="Comma-separated output formats (e.g., png,pdf)",
    )
    args = parser.parse_args()

    outputs_root = Path("outputs/plume_experiments") / args.run_name
    summary_root = outputs_root / "summary"
    formats = _as_formats(args.formats)
    only = _as_only(args.only)
    only_set = set(only) if only else None

    def _want(tag: str) -> bool:
        return only_set is None or tag in only_set

    def _metrics(*parts: str) -> Path:
        return outputs_root.joinpath(*parts) / "metrics.json"

    written = 0

    noise_levels = [("small", {}), ("medium", {}), ("large", {})]
    comm_loss_levels = [("small", COMM_LOSS_SMALL), ("medium", COMM_LOSS_MEDIUM), ("large", COMM_LOSS_LARGE)]

    # Exp04: Binary vs continuous
    if _want("exp04"):
        s_bin = _load_summary(_metrics("exp02_binary", "eval"))
        s_cont = _load_summary(_metrics("exp03_continuous", "eval"))
        if s_bin and s_cont:
            plot_compare_bar(
                labels=["binary", "continuous"],
                values=[s_bin["mean_return"], s_cont["mean_return"]],
                title="Binary vs Continuous Observations (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp04_binary_vs_continuous.png",
                formats=formats,
                show_error_bars=False,
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp04 (missing metrics).")

    # Exp05: Proximity sensors
    if _want("exp05"):
        s_base = _load_summary(_metrics("exp03_continuous", "eval"))
        s_no_prox = _load_summary(_metrics("exp05_no_prox", "eval"))
        if s_base and s_no_prox:
            plot_compare_bar(
                labels=["with_prox", "no_prox"],
                values=[s_base["mean_return"], s_no_prox["mean_return"]],
                title="Effect of Proximity Sensors (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp05_prox_on_vs_off.png",
                formats=formats,
                show_error_bars=False,
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp05 (missing metrics).")

    # Exp07/Exp08: Static<->Dynamic cross-evaluation (absolute returns)
    if _want("exp07") or _want("exp08") or _want("exp07_08"):
        s_static_base = _load_summary(_metrics("exp03_continuous", "eval"))
        s_dynamic_base = _load_summary(_metrics("exp06_dynamic", "eval"))
        s_static_on_dynamic = _load_summary(_metrics("exp07_static_on_dynamic", "eval"))
        s_dynamic_on_static = _load_summary(_metrics("exp08_dynamic_on_static", "eval"))
        if s_static_base and s_dynamic_base and s_static_on_dynamic and s_dynamic_on_static:
            plot_grouped_bar(
                x_labels=["Tested on Dynamic", "Tested on Static"],
                series={
                    "Baseline (trained on target env)": [
                        float(s_dynamic_base["mean_return"]),
                        float(s_static_base["mean_return"]),
                    ],
                    "Transfer (trained on other env)": [
                        float(s_static_on_dynamic["mean_return"]),
                        float(s_dynamic_on_static["mean_return"]),
                    ],
                },
                title="Static vs Dynamic Cross-Evaluation (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp07_08_cross_evaluation.png",
                formats=formats,
                value_label_fmt="{:.2f}",
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp07/08 cross-evaluation (missing metrics).")

    # Exp10: Sample longevity sweep
    if _want("exp10"):
        s_short = _load_summary(_metrics("exp10_dynamic_longevity_short", "eval"))
        s_med = _load_summary(_metrics("exp10_dynamic_longevity_medium", "eval"))
        s_long = _load_summary(_metrics("exp10_dynamic_longevity_long", "eval"))
        if s_short and s_med and s_long:
            plot_compare_bar(
                labels=["20%", "40%", "60%"],
                values=[s_short["mean_return"], s_med["mean_return"], s_long["mean_return"]],
                title="Sample Longevity Sweep (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp10_sample_longevity.png",
                formats=formats,
                show_error_bars=False,
                palette="sequential",
            )
            written += 1
        else:
            print("Skipping exp10 (missing metrics).")

    # Exp18: Dynamic (single-source) vs dynamic (multi-source)
    if _want("exp18"):
        s_dynamic = _load_summary(_metrics("exp06_dynamic", "eval"))
        s_multi = _load_summary(_metrics("exp18_dynamic_multi_source", "eval"))
        if s_dynamic and s_multi:
            plot_compare_bar(
                labels=["single_source", "multi_source"],
                values=[s_dynamic["mean_return"], s_multi["mean_return"]],
                title="Dynamic Training: Single-Source vs Multi-Source (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp18_dynamic_multi_source_training.png",
                formats=formats,
                show_error_bars=False,
            )
            written += 1
        else:
            print("Skipping exp18 (missing metrics).")

    # Exp19: Boundary spawn vs random spawn (static + dynamic + multi-source)
    if _want("exp19"):
        s_static_boundary = _load_summary(_metrics("exp03_continuous", "eval"))
        s_dynamic_boundary = _load_summary(_metrics("exp06_dynamic", "eval"))
        s_multi_boundary = _load_summary(_metrics("exp18_dynamic_multi_source", "eval"))

        s_static_random = _load_summary(_metrics("exp19_static_random_spawn", "eval"))
        s_dynamic_random = _load_summary(_metrics("exp19_dynamic_random_spawn", "eval"))
        s_multi_random = _load_summary(_metrics("exp19_dynamic_multi_source_random_spawn", "eval"))

        if (
            s_static_boundary
            and s_dynamic_boundary
            and s_multi_boundary
            and s_static_random
            and s_dynamic_random
            and s_multi_random
        ):
            plot_grouped_bar(
                x_labels=["Static", "Dynamic (single)", "Dynamic (multi)"],
                series={
                    "Boundary spawn": [
                        float(s_static_boundary["mean_return"]),
                        float(s_dynamic_boundary["mean_return"]),
                        float(s_multi_boundary["mean_return"]),
                    ],
                    "Random spawn": [
                        float(s_static_random["mean_return"]),
                        float(s_dynamic_random["mean_return"]),
                        float(s_multi_random["mean_return"]),
                    ],
                },
                title="Do Agents Learn with Random Spawning? (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp19_random_spawn_vs_boundary.png",
                formats=formats,
                value_label_fmt="{:.2f}",
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp19 (missing metrics).")

    # Noise robustness (base)
    if _want("exp12"):
        s_noise = {tag: _load_summary(_metrics("exp12_noise", tag)) for tag, _ in noise_levels}
        s_base_clean = _load_summary(_metrics("exp03_continuous", "eval"))
        if all(s_noise.values()) and s_base_clean:
            base_return = float(s_base_clean["mean_return"])
            noise_returns = {tag: float(s_noise[tag]["mean_return"]) for tag, _ in noise_levels}  # type: ignore[index]
            plot_compare_bar(
                labels=["default", "small", "medium", "large"],
                values=[base_return, noise_returns["small"], noise_returns["medium"], noise_returns["large"]],
                title="Noise Robustness (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp12_noise_robustness.png",
                formats=formats,
                show_error_bars=False,
                palette="sequential",
            )
            written += 1
        else:
            print("Skipping exp12 (missing metrics).")

    # Exp13: Communication radius sweep
    if _want("exp13"):
        s_comm_short = _load_summary(_metrics("exp13_comm_short", "eval"))
        s_comm_med = _load_summary(_metrics("exp13_comm_medium", "eval"))
        s_comm_long = _load_summary(_metrics("exp13_comm_long_2000", "eval"))
        s_base = _load_summary(_metrics("exp03_continuous", "eval"))
        if s_base and s_comm_short and s_comm_med and s_comm_long:
            plot_compare_bar(
                labels=[
                    f"short ({COMM_RADIUS_SHORT})",
                    f"medium ({COMM_RADIUS_MEDIUM})",
                    "base (default=1000)",
                    f"long ({COMM_RADIUS_LONG})",
                ],
                values=[
                    s_comm_short["mean_return"],
                    s_comm_med["mean_return"],
                    s_base["mean_return"],
                    s_comm_long["mean_return"],
                ],
                title="Communication Radius Sweep (Mean Return)",
                ylabel="Mean Return",
                out_path=summary_root / "exp13_comm_radius.png",
                formats=formats,
                show_error_bars=False,
                palette="sequential",
            )
            written += 1
        else:
            print("Skipping exp13 (missing metrics).")

    # Exp14: Comm-loss robustness (base)
    if _want("exp14"):
        s_comm_loss = {tag: _load_summary(_metrics("exp14_comm_loss", tag)) for tag, _ in comm_loss_levels}
        s_base_clean = _load_summary(_metrics("exp03_continuous", "eval"))
        if all(s_comm_loss.values()) and s_base_clean:
            plot_compare_lines(
                x_labels=["default", *[tag for tag, _ in comm_loss_levels]],
                series={
                    "base": [
                        s_base_clean["mean_return"],
                        *[s_comm_loss[tag]["mean_return"] for tag, _ in comm_loss_levels],  # type: ignore[index]
                    ],
                },
                title="Communication Loss Robustness (Base Model)",
                ylabel="Mean Return",
                out_path=summary_root / "exp14_comm_loss_robustness.png",
                formats=formats,
            )
            written += 1
        else:
            print("Skipping exp14 (missing metrics).")

    # Exp15: Noise training vs base
    if _want("exp15"):
        s_noise_base = {tag: _load_summary(_metrics("exp12_noise", tag)) for tag, _ in noise_levels}
        s_noise_trained = {tag: _load_summary(_metrics("exp15_noise_trained", tag)) for tag, _ in noise_levels}
        if all(s_noise_base.values()) and all(s_noise_trained.values()):
            plot_compare_lines(
                x_labels=[tag for tag, _ in noise_levels],
                series={
                    "base": [s_noise_base[tag]["mean_return"] for tag, _ in noise_levels],  # type: ignore[index]
                    "noise_trained": [
                        s_noise_trained[tag]["mean_return"] for tag, _ in noise_levels  # type: ignore[index]
                    ],
                },
                title="Does Noise Training Improve Robustness?",
                ylabel="Mean Return",
                out_path=summary_root / "exp15_noise_training_comparison.png",
                formats=formats,
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp15 (missing metrics).")

    # Exp16: Comm-loss training vs base
    if _want("exp16"):
        s_comm_loss_base = {tag: _load_summary(_metrics("exp14_comm_loss", tag)) for tag, _ in comm_loss_levels}
        s_comm_loss_trained = {
            tag: _load_summary(_metrics("exp16_comm_loss_trained", tag)) for tag, _ in comm_loss_levels
        }
        if all(s_comm_loss_base.values()) and all(s_comm_loss_trained.values()):
            plot_compare_lines(
                x_labels=[tag for tag, _ in comm_loss_levels],
                series={
                    "base": [
                        s_comm_loss_base[tag]["mean_return"] for tag, _ in comm_loss_levels  # type: ignore[index]
                    ],
                    "comm_loss_trained": [
                        s_comm_loss_trained[tag]["mean_return"] for tag, _ in comm_loss_levels  # type: ignore[index]
                    ],
                },
                title="Does Comm-Loss Training Improve Robustness?",
                ylabel="Mean Return",
                out_path=summary_root / "exp16_comm_loss_training_comparison.png",
                formats=formats,
                palette="paired",
            )
            written += 1
        else:
            print("Skipping exp16 (missing metrics).")

    # Exp17: Collision-penalty curriculum
    if _want("exp17"):
        s_base_pen = _load_summary(_metrics("exp17_base_high_penalty", "eval"))
        s_curr = _load_summary(_metrics("exp17_collision_curriculum", "eval"))
        if s_base_pen and s_curr:
            plot_compare_bar(
                labels=["base (penalty=-1.0)", "fine-tuned"],
                values=[s_base_pen["mean_collisions"], s_curr["mean_collisions"]],
                title="Collision Penalty Curriculum (Mean Collisions)",
                ylabel="Mean collisions",
                out_path=summary_root / "exp17_collision_curriculum_collisions.png",
                formats=formats,
                show_error_bars=False,
                palette="paired",
            )
            plot_compare_bar(
                labels=["base (penalty=-1.0)", "fine-tuned"],
                values=[s_base_pen["mean_return"], s_curr["mean_return"]],
                title="Collision Penalty Curriculum (Mean Return)",
                ylabel="Mean return",
                out_path=summary_root / "exp17_collision_curriculum_returns.png",
                formats=formats,
                show_error_bars=False,
                palette="paired",
            )
            written += 2
        else:
            print("Skipping exp17 (missing metrics).")

    print(f"Done. Wrote {written} plot(s) to {summary_root}")


if __name__ == "__main__":
    main()
