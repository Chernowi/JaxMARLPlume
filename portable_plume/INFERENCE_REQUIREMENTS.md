# Portable Plume Agent — Minimal Compute & Memory (Simple)

This answers: **minimum memory and compute to run the portable plume agent network on one agent’s Raspberry Pi at 60 Hz**, and **the smallest Raspberry Pi that can run it easily**.

Scope: **agent network inference only** (the NumPy model in `portable_plume/`). This does not include the environment simulation, sensing, rendering, or any mapping logic.

## Quick answer (per agent @ 60 Hz)

Assumptions for the bundled checkpoint and a “worst-case visibility” timestep:
- Inference runs independently on each agent device: `A=1`
- the local observation can include all agent entities: `E=4` (max tokens visible)
- checkpoint dims: `D=14`, `H=32`, transformer layers=2 (from `portable_plume/weights/agent.safetensors`)

Minimum memory (model-only):
- **Weights (stored)**: ~`52.5 KiB` (fp32) | ~`26.3 KiB` (fp16) | ~`13.1 KiB` (int8)
- **Peak activation buffers (rough fp32 upper bound)**: ~`6.7 KiB`
- **Input/hidden buffers (fp32)**:
  - `obs`: `A*E*D*4 = 1*4*14*4 = 224 B` (~0.22 KiB)
  - `hs`: `A*1*H*4 = 1*1*32*4 = 128 B` (~0.13 KiB)
- **Total working-set for one forward pass (fp32 weights + fp32 activations)**: ~`52.5 + 6.7 + 0.22 + 0.13 ≈ 59.6 KiB`

Minimum compute (model-only):
- **Per step**: ~`68.8K MACs/step` ≈ `138K FLOPs/step`
- **At 60 Hz**: `138K * 60 ≈ 8.26 MFLOPs/s`

These numbers are small.

## Smallest Raspberry Pi that runs it easily

Running `portable_plume/` “as-is” requires **Linux + Python 3 + NumPy**. That rules out microcontroller boards like **Raspberry Pi Pico**.

The smallest (physical size) commonly available Pi that should run this comfortably is:
- **Raspberry Pi Zero 2 W** (quad-core Cortex-A53, 512 MB RAM)

Why Zero 2 W is the safe “smallest easy” choice:
- The model’s compute requirement at 60 Hz (~8.26 MFLOPs/s for the bundled checkpoint and the assumed observation size) is far below what the Zero 2 W CPU can sustain.
- RAM is ample for Linux + Python + NumPy; the model itself is only ~tens of KiB, and the OS/runtime overhead dominates.

Older **Raspberry Pi Zero W** (single-core) may also work, but “easily” is less certain due to much lower CPU headroom and generally slower Python/NumPy performance.

## How to reproduce these numbers

Use the included profiler:

```bash
python portable_plume/profile_inference.py \
  --weights portable_plume/weights/agent.safetensors \
  --batch-stats portable_plume/weights/agent_batch_stats.safetensors \
  --meta portable_plume/agent_meta.json \
  --num-agents 1 \
  --num-entities 4 \
  --control-hz 60
```

To measure actual wall-clock time on a specific Raspberry Pi:

```bash
python portable_plume/profile_inference.py \
  --weights portable_plume/weights/agent.safetensors \
  --batch-stats portable_plume/weights/agent_batch_stats.safetensors \
  --meta portable_plume/agent_meta.json \
  --num-agents 1 \
  --num-entities 4 \
  --bench-iters 1000
```
