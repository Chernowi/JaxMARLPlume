# Plume Experiments

This folder contains a small, resumable experiment harness for the JaxMARL **Plume** environment:
- Train models (TransfQMix, based on `baselines/QLearning/config/alg/transf_qmix_plume.yaml`)
- Evaluate models with additional metrics (samples, boundary distance, collisions)
- Produce plots while executing (per-experiment `metrics.png`)

## Run full experiment suite

```bash
python -m scripts.plume_experiments.run_experiments --run-name full_run
```

- Progress is tracked in `outputs/plume_experiments/<run-name>/progress.json`.
- Models are saved under `models/plume_experiments/<run-name>/...`.
- Visualizations are saved under `renders/plume_experiments/<run-name>/...`.
- Evaluation defaults to `--inference-mode numpy` and `--num-eval-episodes 100`.
- `mean_return` is the **team return** (sum of per-agent rewards), consistent with training (`rewards["__all__"]`).

## Re-run evaluation only (no training, no renders)

```bash
python -m scripts.plume_experiments.run_experiments --run-name full_run --eval-only --force --inference-mode numpy
```

## Generate renders only (no training, no evaluation)

```bash
python -m scripts.plume_experiments.run_experiments --run-name full_run --viz-only --force --inference-mode torch
```

- `--force` overwrites existing `episode_XX.gif` files (otherwise existing GIFs are skipped).

## PyTorch inference (no JAX policy)

This evaluates the **same trained checkpoint** using a PyTorch reimplementation of the agent network (including the fast-attention path used during training).
It requires `torch` to be installed in your environment.

```bash
python -m scripts.plume_experiments.run_experiments --run-name full_run --eval-only --force --inference-mode torch
```

## Regenerate summary plots (no training/eval)

```bash
python -m scripts.plume_experiments.plot_summary --run-name full_run
```

- Reads existing `outputs/plume_experiments/<run-name>/**/metrics.json`.
- Overwrites plots in `outputs/plume_experiments/<run-name>/summary`.
- Optional formats: `--formats png,pdf`

Note: `run_experiments.py` runs visualizations on CPU by default to avoid GPU out-of-memory errors when the training process has already preallocated most GPU memory. To force GPU visualization, set `PLUME_VIZ_USE_GPU=1`.

## GPU OOM avoidance

By default, `run_experiments.py` runs **training** and **evaluation** in fresh subprocesses to avoid GPU out-of-memory errors caused by long-lived JAX processes holding onto compiled executables/device buffers.

- Disable subprocess training: set `PLUME_TRAIN_SUBPROCESS=0`
- Disable subprocess eval: set `PLUME_EVAL_SUBPROCESS=0`
- Eval runs on CPU by default (to keep GPU memory free): set `PLUME_EVAL_USE_GPU=1` to use GPU
- Training subprocess defaults to `TF_GPU_ALLOCATOR=cuda_malloc_async` (override by exporting `TF_GPU_ALLOCATOR` yourself)

## Smoke test (1M steps)

```bash
python -m scripts.plume_experiments.smoke_test --timesteps 1000000 --run-name smoke_test
```

## Train only static models (no eval/viz/plots)

```bash
python -m scripts.plume_experiments.train_static_models --run-name full_run --force
```

To disable W&B (recommended if you don't want network access):

```bash
python -m scripts.plume_experiments.train_static_models --run-name full_run --force --wandb-mode disabled
```

## Fine-tuning from an existing checkpoint

`baselines/QLearning/transf_qmix.py:single_run` supports initializing training from a saved `.safetensors` checkpoint
via these optional config keys (merged from `cfg["alg"]`):

- `INIT_MODEL_PATH`: path to `<alg>_<env>_seedX_vmapY.safetensors` (expects both `agent` and `mixer` params)
- `INIT_BATCH_STATS_PATH`: optional; defaults to `<...>_batch_stats.safetensors` if present
- `INIT_TIMESTEPS`, `INIT_UPDATES`: optional counters (useful to start epsilon at its final value)
- `INIT_TRAIN_STATE_STEP`: optional optimizer-step counter (useful for LR schedules)

The plume harness uses this for `exp17_collision_curriculum` (fine-tunes `exp03_continuous` with a stronger collision penalty).

## Weights & Biases logging

These scripts use the W&B settings from `baselines/QLearning/config/config.yaml` by default.

- Force online logging: `python -m scripts.plume_experiments.run_experiments --wandb-mode online`
- Disable W&B: `python -m scripts.plume_experiments.run_experiments --wandb-mode disabled`
- Override project/entity: `python -m scripts.plume_experiments.run_experiments --wandb-entity <entity> --wandb-project <project>`
