import jax
import jax.numpy as jnp
import numpy as np
from .baselines import JaxMARLWrapper, CTRolloutManager
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from functools import partial

class TransformersCTRolloutManager(CTRolloutManager):
    # wraps envs the rollout manager for managing transformers observations and states matrices 
    
    def __init__(self, env: MultiAgentEnv, batch_size:int):

        # SMAX
        if 'smax' in env.name.lower():
            # For SMAX the simplest approach is to post-process the obs, since they already contain a matrix structure 
            super().__init__(env, batch_size, training_agents=None, preprocess_obs=True)
            self._preprocess_obs = self.smax_obs_vec_to_matrix
            self.global_state = self.smax_global_state

        # SPREAD  
        elif 'spread' in env.name.lower():
            # For SPREAD it is simpler to build the obs from scratch as matrices
            super().__init__(env, batch_size, training_agents=None, preprocess_obs=False)
            if any(issubclass(parent, JaxMARLWrapper) for parent in type(env).__mro__): #apply the wrapped get_obs to the child env class
                self._env._env.get_obs = self.spread_wrapped_get_obs
            else:
                self._env.get_obs = self.spread_wrapped_get_obs
            self.global_state = lambda obs, state: obs['world_state']

        # Plume
        elif 'plume' in env.name.lower():
            # Plume returns per-agent entity matrices; we want a global (k, z) state matrix consisting
            # of unique entities (agents) with ABSOLUTE positions normalized to [0,1] for TransfQMix.
            # This matches how MPE_spread and SMAX handle global state (absolute positions).
            super().__init__(env, batch_size, training_agents=None, preprocess_obs=False)
            
            # Get base env through wrapper chain
            base_env = env
            while hasattr(base_env, '_env'):
                base_env = base_env._env
            self._plume_base_env = base_env
            
            # Use map dimensions for normalization (absolute positions in [0,1])
            self._plume_map_width = float(base_env.map_width)
            self._plume_map_height = float(base_env.map_height)

            def plume_global_state(obs, state):
                # state can be the env state itself or a wrapper state (e.g., LogEnvState)
                env_state = getattr(state, 'env_state', state)
                env = self._plume_base_env
                
                # Agents - use ABSOLUTE positions normalized to [0,1]
                # This matches how MPE_spread provides world_state (absolute positions)
                pos = env_state.pos  # (n_agents, 2)
                heading = env_state.heading  # (n_agents,)
                
                # Absolute positions normalized to [0, 1]
                abs_x = (pos[:, 0] / self._plume_map_width)[:, None]
                abs_y = (pos[:, 1] / self._plume_map_height)[:, None]
                
                # Heading sin/cos (already in [-1, 1])
                sin_h = jnp.sin(heading)[:, None]
                cos_h = jnp.cos(heading)[:, None]
                
                # Reuse features already computed in the env observations to avoid recomputation
                # (especially proximity sensors which scan over max_samples).
                # Self entity row `i` in obs[agent_i] is always visible.
                contam = jnp.stack(
                    [obs[agent][i, 4] for i, agent in enumerate(env.agents)],
                    axis=0,
                )[:, None]

                if env.use_proximity_sensors:
                    prox_start = 5
                    prox_end = prox_start + 8
                    proximity_sensors = jnp.stack(
                        [obs[agent][i, prox_start:prox_end] for i, agent in enumerate(env.agents)],
                        axis=0,
                    )  # (n_agents, 8)

                if env.use_proximity_sensors:
                    agent_feats = jnp.concatenate(
                        (abs_x, abs_y, sin_h, cos_h, contam, proximity_sensors),
                        axis=1,
                    )
                else:
                    agent_feats = jnp.concatenate(
                        (abs_x, abs_y, sin_h, cos_h, contam),
                        axis=1,
                    )
                return agent_feats

            self.global_state = plume_global_state
        
        else:
            raise NotImplementedError('This implemention currently supports only MPE_spread and SMAX')
        

    @partial(jax.jit, static_argnums=0)
    def smax_obs_vec_to_matrix(self, obs, extra_feats):
        # extract the features relative to others and self and make a matrix
        others_feats = obs[:(self._env.obs_size-len(self._env.own_features))].reshape(-1, len(self._env.unit_features))
        self_feats = obs[-len(self._env.own_features):]
        pad_width = [(0, max(0, others_feats.shape[-1] - self_feats.shape[-1]))]
        self_feats = jnp.pad(self_feats, pad_width, mode='constant', constant_values=0)
        rel_feats = jnp.concatenate((others_feats, self_feats[np.newaxis, :]), axis=0)
        # the last obs vector refers to self
        is_self_feat = jnp.zeros(self.num_allies+self.num_enemies).at[-1].set(1)
        # first are teamates, then enemies and finally the self
        is_agent_feat = jnp.concatenate((jnp.ones(self._env.num_allies-1), jnp.zeros(self._env.num_enemies), jnp.ones(1)))
        feats = jnp.concatenate((
            rel_feats,
            is_agent_feat[:, None],
            is_self_feat[:, None],
        ), axis=1)
        return feats
            
    @partial(jax.jit, static_argnums=0)
    def smax_global_state(self, obs, state):
        # extract the main feats that are defined for all the entities
        main_feats = obs['world_state'][:len(self._env.own_features)*(self._env.num_allies+self._env.num_enemies)]
        main_feats = main_feats.reshape(self._env.num_allies+self._env.num_enemies, -1)
        
        # the other feats are is_agent and unit_type, defined for each entity
        other_feats = obs['world_state'][len(self._env.own_features)*(self._env.num_allies+self._env.num_enemies):]
        other_feats = jnp.swapaxes(other_feats.reshape(-1, self._env.num_allies+self._env.num_enemies), 0,1)
        
        return jnp.concatenate((main_feats, other_feats), axis=1)
    
    @partial(jax.jit, static_argnums=0)
    def spread_wrapped_get_obs(self, state):
        """
        - Obs feats: [d_x, d_y, is_self, is_agent]
        - State feats: [x, y, vel_x, vel_y, is_agent]
        """
        # relative position between agents and other entities
        rel_pos = state.p_pos - state.p_pos[:self._env.num_agents, None, :]
        is_self_feat  = (jnp.arange(self._env.num_entities) == jnp.arange(self._env.num_agents)[:, np.newaxis])
        is_agent_feat = jnp.tile(
            jnp.concatenate((jnp.ones(self._env.num_agents), jnp.zeros(self._env.num_landmarks))),
            (self._env.num_agents, 1)
        )
        feats = jnp.concatenate((
            rel_pos,
            is_self_feat[:, :, None],
            is_agent_feat[:, :, None],
        ), axis=2)

        obs = {
            a:feats[i]
            for i, a in enumerate(self._env.agents)
        }
        
        obs['world_state'] = jnp.concatenate((
            state.p_pos,
            state.p_vel,
            is_agent_feat[0][:, None]
        ), axis=1)
        
        return obs
