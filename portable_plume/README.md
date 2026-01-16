# portable_plume (standalone inference only)

This folder is the absolute minimum needed to run **inference** for a trained Plume **agent network** (no simulation, no JAX, no PyTorch).

## Requirements
- Python 3
- NumPy

## Contents
- `run_inference.py`: CLI that loads weights + runs one forward pass
- `plume_agent_numpy.py`: NumPy implementation of the trained Transformer agent
- `safetensors_pure.py`: tiny `.safetensors` reader (no `safetensors` dependency)
- `agent_meta.json`: minimal hyperparameters not inferable from weights
- `weights/agent.safetensors`: trained parameters (agent + mixer present; inference uses only `agent,*`)
- `weights/agent_batch_stats.safetensors`: BatchNorm running stats (optional but used if present)

## Quick start (single forward pass)
1) Create an observation tensor `obs.npy` with shape `(A, E, D)`:
- `A`: number of agents (e.g. 4)
- `E`: number of entity tokens per agent observation (environment-dependent)
- `D`: observation feature dimension (must match the checkpoint; for the included weights, `D=14`)

2) Run inference:
```bash
python portable_plume/run_inference.py \
  --weights portable_plume/weights/agent.safetensors \
  --batch-stats portable_plume/weights/agent_batch_stats.safetensors \
  --meta portable_plume/agent_meta.json \
  --obs obs.npy \
  --out out.npz
```

If you’ve copied `portable_plume/` out of this repo, you can also run it from its parent directory:
```bash
python portable_plume/run_inference.py --weights portable_plume/weights/agent.safetensors --meta portable_plume/agent_meta.json --obs obs.npy --out out.npz
```

`out.npz` contains:
- `new_hs`: updated hidden state, shape `(A, 1, H)`
- `q`: per-agent Q-values, shape `(A, action_dim)`
- `actions`: greedy actions, shape `(A,)`

If you also pass `--hs hs.npy` and/or `--resets resets.npy` (boolean `(A,)`), it will use them.

## Notes
- This implements the same architecture used by the project’s Torch reference (`scripts/plume_experiments/torch_inference.py`), but runs in NumPy only.
- The model is recurrent via a single-token hidden state (`hs`) prepended to the observation tokens.

## Profiling compute / memory
To estimate parameter count, memory footprint, and per-step MACs/FLOPs for a given `(A,E,D)`:
```bash
python portable_plume/profile_inference.py \
  --weights portable_plume/weights/agent.safetensors \
  --batch-stats portable_plume/weights/agent_batch_stats.safetensors \
  --meta portable_plume/agent_meta.json \
  --num-agents 4 \
  --num-entities 4 \
  --control-hz 10
```

Add `--bench-iters 1000` to time the NumPy forward pass on your current machine (useful for Raspberry Pi validation).
