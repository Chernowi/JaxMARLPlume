# JaxMARL Plume Environment

A JAX-based multi-agent reinforcement learning environment for **contamination boundary detection** using collaborative autonomous agents. This project extends the [JaxMARL](https://github.com/FLAIROx/JaxMARL) framework with a novel **Plume** environment designed for research in multi-agent coordination and environmental monitoring.

<p align="center">
  <img src="docs/imgs/plume.png" alt="Plume Environment" width="700"/>
</p>

## Overview

This repository is built upon the [JaxMARL](https://github.com/FLAIROx/JaxMARL) framework, a high-performance library for multi-agent reinforcement learning that leverages JAX for hardware-accelerated, vectorized environment execution. The original framework supports various environments including MPE, SMAX, Overcooked, and Hanabi.

**This fork adds the Plume environment**, a simulation where teams of autonomous agents navigate a 2D domain to detect and sample boundaries between contaminated and uncontaminated regions. The environment supports:

- **Static and dynamic contamination fields** - Time-varying plume evolution using advection-diffusion physics
- **Binary or continuous contamination sensing** - Flexible observation modes for different research scenarios
- **Entity-based observations** - Compatible with transformer architectures
- **Boundary crossing rewards** - Agents learn to collaboratively map contamination boundaries
- **Communication constraints** - Configurable communication radius and packet loss

The training algorithm used is **TransfQMix**, a transformer-based extension of QMIX that leverages self-attention mechanisms to handle variable numbers of entities and enable better coordination between agents.

**Report**

A pdf containing the thesis document for this work, where the complete description is, can be found in [report.pdf](report.pdf).

**Website**

A website presenting the renders for the different training runs of the experiments done in this work, along with an interactive page where the reader can test the trained system interactively, can be found [here](http://pedroagundez.es)


## Installation

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended) or CPU
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/chernowi/JaxMARLPlume.git
cd JaxMARLPlume

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### JAX GPU Installation

For GPU support, install JAX with CUDA. See the [official JAX installation guide](https://github.com/google/jax#installation) for your specific CUDA version:

```bash
# Example for CUDA 12
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

## Quick Start

### Basic Environment Usage

```python
import jax
from jaxmarl import make

# Create the Plume environment
env = make("plume", num_agents=4)

# Initialize environment
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)
obs, state = env.reset(subkey)

# Run a step
key, subkey = jax.random.split(key)
actions = {agent: env.action_space(agent).sample(subkey) for agent in env.agents}
obs, state, rewards, dones, infos = env.step(subkey, state, actions)
```

### Run Training

The primary way to train a TransfQMix model on the Plume environment is using the Hydra-based training script:

```bash
# Basic training run (uses config/config.yaml + config/alg/transf_qmix_plume.yaml)
python baselines/QLearning/transf_qmix.py alg=transf_qmix_plume

# Override parameters from command line
python baselines/QLearning/transf_qmix.py alg=transf_qmix_plume \
  alg.TOTAL_TIMESTEPS=10000000 \
  alg.NUM_ENVS=16 \
  alg.ENV_KWARGS.num_agents=6

# Change wandb settings
python baselines/QLearning/transf_qmix.py alg=transf_qmix_plume \
  WANDB_MODE=disabled
```

For running predefined experiment suites with automatic evaluation and visualization:

```bash
# Run the full experiment suite
python -m scripts.plume_experiments.run_experiments --run-name my_experiment
```

## Configuration

### Main Configuration Files

The training uses [Hydra](https://hydra.cc/) for configuration management. Configs are composed from:

| File | Purpose |
|------|---------||
| `baselines/QLearning/config/config.yaml` | Global training settings (seeds, wandb, save paths) |
| `baselines/QLearning/config/alg/transf_qmix_plume.yaml` | TransfQMix algorithm and Plume environment hyperparameters |

Hydra allows overriding any parameter from the command line using dot notation (e.g., `alg.LR=0.0005`).

### Key Environment Parameters

Configure these in `transf_qmix_plume.yaml` under `ENV_KWARGS`:

```yaml
ENV_KWARGS:
  num_agents: 4                    # Number of collaborative agents
  map_width: 2500                  # Environment width in pixels
  map_height: 1667                 # Environment height in pixels
  max_steps: 100                   # Episode length
  
  # Movement
  speed: 10.0                      # Agent velocity (pixels/step)
  turn_rate: 0.45                  # Max angular velocity (radians/step)
  
  # Contamination
  contamination_mode: "continuous" # "continuous" or "binary"
  dynamic_mode: false              # Enable time-varying contamination
  data_path: "episode_data/plume/env_blurred.npz"
  
  # Communication & Sensing
  comm_radius: 1000                # Agent communication range
  use_proximity_sensors: true      # Include proximity sensors
  exclusion_radius: 40             # Min distance between boundary samples
  
  # Rewards
  r_boundary_crossing: 1.0         # Reward for detecting boundary
  agent_collision_penalty: -0.5    # Penalty for agent collisions
```

### TransfQMix Hyperparameters

Key settings in `transf_qmix_plume.yaml`:

```yaml
# Training
NUM_ENVS: 8                     # Parallel environments
TOTAL_TIMESTEPS: 20000000       # Total training steps
BUFFER_SIZE: 15000              # Replay buffer size
BUFFER_BATCH_SIZE: 32           # Batch size for updates
N_MINI_UPDATES: 1               # Network updates per data chunk
LR: 0.001                       # Learning rate
GAMMA: 0.9                      # Discount factor
TD_LAMBDA: 0.6                  # TD-lambda for credit assignment
TARGET_UPDATE_INTERVAL: 200     # Target network update frequency

# Exploration
EPSILON_START: 1.0              # Initial exploration
EPSILON_FINISH: 0.05            # Final exploration
EPSILON_ANNEAL_TIME: 500000     # Exploration decay steps

# Transformer Agent Architecture
AGENT_HIDDEN_DIM: 32            # Hidden dimension
AGENT_TRANSF_NUM_LAYERS: 2      # Number of transformer layers
AGENT_TRANSF_NUM_HEADS: 4       # Attention heads
AGENT_TRANSF_DIM_FF: 32         # Feed-forward dimension
USE_FAST_ATTENTION: true        # Use optimized attention

# Transformer Mixer Architecture
MIXER_TRANSF_NUM_LAYERS: 2
MIXER_TRANSF_NUM_HEADS: 4
MIXER_TRANSF_DIM_FF: 32
```

## Weights & Biases Logging

### Setup

1. Create an account at [wandb.ai](https://wandb.ai)
2. Login: `wandb login`
3. Configure credentials in `baselines/QLearning/config/config.yaml`:

```yaml
ENTITY: "your-wandb-username"
PROJECT: "your-project-name"
WANDB_MODE: "online"              # "online", "offline", or "disabled"
```

### Command-Line Overrides

```bash
# Using transf_qmix.py directly
python baselines/QLearning/transf_qmix.py alg=transf_qmix_plume \
  WANDB_MODE=online \
  ENTITY=my-team \
  PROJECT=plume-experiments

# Disable wandb completely
python baselines/QLearning/transf_qmix.py alg=transf_qmix_plume WANDB_MODE=disabled

# Using the experiment harness
python -m scripts.plume_experiments.run_experiments --wandb-mode disabled
```

## Output Structure

When running `transf_qmix.py` directly, models are saved to the path specified in `config.yaml`:

```
models/<env_name>/
├── transf_qmix_<env>_seed0_vmap0.safetensors           # Model weights
├── transf_qmix_<env>_seed0_vmap0_batch_stats.safetensors  # BatchNorm stats
└── transf_qmix_<env>_seed0_config.yaml                 # Run configuration
```

When using the experiment harness (`run_experiments.py`), outputs are organized as:

```
models/plume_experiments/<run-name>/
├── exp03_continuous/plume/
│   ├── transf_qmix_exp03_continuous_plume_seed0_vmap0.safetensors
│   ├── transf_qmix_exp03_continuous_plume_seed0_vmap0_batch_stats.safetensors
│   └── transf_qmix_exp03_continuous_plume_seed0_config.yaml
│
outputs/plume_experiments/<run-name>/
├── progress.json                 # Experiment progress tracking
├── exp03_continuous/
│   └── metrics.json             # Evaluation metrics
└── summary/
    └── *.png                    # Summary plots

renders/plume_experiments/<run-name>/
└── exp03_continuous/
    └── episode_*.gif            # Episode visualizations
```

## Dynamic Plume Episodes

The environment supports time-varying contamination fields for more realistic scenarios.

### Generating Dynamic Episodes

Use the built-in generator to create advection-diffusion simulations:

```bash
# Generate episodes with default settings
python episode_data/dynamic_plume/generate_frames.py \
  --output-dir episode_data/dynamic_plume/dynamic_simulations \
  --num-episodes 100 \
  --num-steps 400 \
  --shape 600 800

# Generate with custom vortex parameters
python episode_data/dynamic_plume/generate_frames.py \
  --output-dir episode_data/dynamic_plume/custom_sims \
  --num-episodes 50 \
  --num-steps 200 \
  --strength 15.0 \
  --radius 150 \
  --diffusion 0.1
```

### Interactive Episode Designer

Launch the interactive GUI to design custom episodes:

```bash
python episode_data/dynamic_plume/generate_frames.py --interactive
```

This opens a matplotlib interface where you can:
- Click to position the vortex center
- Adjust vortex strength and radius with sliders
- Add multiple contamination sources
- Preview the evolution before saving

### Using Dynamic Episodes for Training

Configure the environment to use dynamic data:

```yaml
ENV_KWARGS:
  dynamic_mode: true
  data_path: "episode_data/dynamic_plume/dynamic_simulations"
  data_key: "contamination"
  data_loop: true  # Loop data when episode exceeds length
```

Or use the predefined experiment:

```bash
python -m scripts.plume_experiments.run_experiments \
  --run-name dynamic_run \
  --experiments exp06_dynamic
```

## Experiment Suite

The repository includes a comprehensive experiment framework with predefined configurations:

| Experiment ID | Description |
|--------------|-------------|
| `exp02_binary` | Binary contamination sensing |
| `exp03_continuous` | Continuous contamination (baseline) |
| `exp05_no_prox` | No proximity sensors |
| `exp06_dynamic` | Dynamic contamination field |
| `exp10_dynamic_longevity_*` | Sample longevity sweep |
| `exp13_comm_*` | Communication radius sweep |
| `exp15_noise_trained_*` | Noise-robust training |
| `exp18_dynamic_multi_source` | Multiple contamination sources |

### Running Specific Experiments

```bash
# Run all experiments
python -m scripts.plume_experiments.run_experiments --run-name full_run

# Run specific experiments
python -m scripts.plume_experiments.run_experiments \
  --run-name my_run \
  --experiments exp03_continuous exp06_dynamic

# Evaluation only (no training)
python -m scripts.plume_experiments.run_experiments \
  --run-name full_run --eval-only --force

# Generate visualizations only
python -m scripts.plume_experiments.run_experiments \
  --run-name full_run --viz-only --force
```

### Smoke Test

Verify your setup with a quick training run:

```bash
python -m scripts.plume_experiments.smoke_test --timesteps 1000000 --run-name smoke_test
```

## Portable Inference

The `portable_plume/` directory contains a minimal, standalone inference implementation that requires only NumPy:

```bash
# Run inference on a saved observation
python portable_plume/run_inference.py \
  --weights portable_plume/weights/agent.safetensors \
  --meta portable_plume/agent_meta.json \
  --obs observation.npy \
  --out output.npz
```

See [portable_plume/README.md](portable_plume/README.md) for details.

## GPU Memory Management

Training can be memory-intensive. The experiment harness includes safeguards:

```bash
# Environment variables for memory management
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_GPU_ALLOCATOR=cuda_malloc_async

# Disable subprocess isolation (not recommended for long runs)
export PLUME_TRAIN_SUBPROCESS=0
export PLUME_EVAL_SUBPROCESS=0

# Force GPU for evaluation (default: CPU to save memory)
export PLUME_EVAL_USE_GPU=1
```

## Project Structure

```
JaxMARLPlume/
├── baselines/
│   └── QLearning/
│       ├── transf_qmix.py           # TransfQMix training script (main entry point)
│       └── config/
│           ├── config.yaml          # Global settings (wandb, seeds, paths)
│           └── alg/
│               └── transf_qmix_plume.yaml  # Plume-specific hyperparameters
├── episode_data/
│   ├── plume/                       # Static contamination maps (.npz)
│   └── dynamic_plume/
│       └── generate_frames.py       # Dynamic episode generator
├── jaxmarl/
│   └── environments/
│       └── plume/
│           ├── plume.py             # Plume environment implementation
│           └── metrics.py           # Evaluation metrics
├── portable_plume/                  # Standalone NumPy inference
├── scripts/
│   └── plume_experiments/           # Experiment harness for batch runs
├── report.pdf                       # Research documentation
└── requirements.txt
```

## Acknowledgments

This project builds upon the excellent [JaxMARL](https://github.com/FLAIROx/JaxMARL) framework. We thank the developers for providing a robust foundation for multi-agent RL research.
