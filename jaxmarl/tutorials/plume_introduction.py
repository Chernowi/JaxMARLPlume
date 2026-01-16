"""
Introduction to the Plume environment with visualization using random actions.

This tutorial demonstrates how to:
1. Create and run the Plume environment
2. Collect a state sequence during rollout
3. Visualize the episode using PlumeVisualizer
"""

import jax
import jax.numpy as jnp
from jaxmarl import make
from jaxmarl.viz.plume_visualizer import PlumeVisualizer

# Parameters
max_steps = 100
seed = 42

# Random key setup
key = jax.random.PRNGKey(seed)
key, key_r, key_a = jax.random.split(key, 3)

# Instantiate environment
# You can customize these parameters:
# - num_agents: number of agents
# - map_width, map_height: environment dimensions
# - contamination_mode: "continuous" or "binary"
env = make(
    'plume',
    num_agents=4,
    map_width=400,
    map_height=300,
    max_steps=max_steps,
    contamination_mode="continuous",
)

# Reset the environment
obs, state = env.reset(key_r)
print('List of agents in environment:', env.agents)
print('Observation space:', env.observation_space(env.agents[0]))
print('Action space:', env.action_space(env.agents[0]))

# Sample random actions
key_a = jax.random.split(key_a, env.num_agents)
actions = {agent: env.action_space(agent).sample(key_a[i]) for i, agent in enumerate(env.agents)}
print('Example action dict:', actions)

# Collect state sequence and rewards
state_seq = [state]
reward_seq = []

for step in range(max_steps):
    # Iterate random keys and sample actions
    key, key_s, key_a = jax.random.split(key, 3)
    key_a = jax.random.split(key_a, env.num_agents)
    actions = {agent: env.action_space(agent).sample(key_a[i]) for i, agent in enumerate(env.agents)}

    # Step environment
    obs, state, rewards, dones, infos = env.step(key_s, state, actions)
    
    state_seq.append(state)
    reward_seq.append(float(rewards[env.agents[0]]))  # All agents share reward
    
    if dones['__all__']:
        print(f'Episode ended at step {step + 1}')
        break

print(f'Total steps: {len(state_seq) - 1}')
print(f'Final sample count: {int(state.sample_count)}')
print(f'Total reward: {sum(reward_seq):.2f}')

# Visualize the episode
print('\nCreating visualization...')
viz = PlumeVisualizer(env, state_seq, reward_seq)
viz.animate(save_fname='plume_random_demo.gif', view=True)
print('Animation saved to plume_random_demo.gif')
