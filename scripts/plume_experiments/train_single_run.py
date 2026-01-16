from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict


def _maybe_warmup_cuda() -> None:
    warmup = os.environ.get("PLUME_WARMUP_CUDA", "1").strip().lower()
    if warmup in {"0", "false", "no"}:
        return

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            import jax
            import jax.numpy as jnp

            devices = jax.devices()
            has_cuda = any(d.platform in {"gpu", "cuda"} for d in devices)
            if not has_cuda:
                return

            x = jnp.ones((64, 64), dtype=jnp.float32)
            jnp.linalg.qr(x)[0].block_until_ready()
            return
        except Exception as e:  # noqa: BLE001 - best-effort warmup for flaky CUDA init
            last_exc = e
            time.sleep(0.5 * (attempt + 1))

    if last_exc is not None:
        print(
            "Warning: CUDA warmup failed; training may crash with a low-level CUDA/cuSolver error.\n"
            "Tips: run `nvidia-smi` once to wake the GPU, disable runtime D3/D3cold for the NVIDIA GPU,\n"
            "or set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.\n"
            f"Warmup error: {last_exc}",
            file=sys.stderr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single plume experiment from a JSON config.")
    parser.add_argument("--config-json", type=str, required=True, help="Path to JSON config dict")
    args = parser.parse_args()

    config_path = Path(args.config_json)
    config: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))

    _maybe_warmup_cuda()

    from baselines.QLearning.transf_qmix import single_run

    single_run(config)

    import wandb

    wandb.finish()


if __name__ == "__main__":
    main()
