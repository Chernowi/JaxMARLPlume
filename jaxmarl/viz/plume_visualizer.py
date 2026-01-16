"""
Plume Environment Visualizer.

A simple visualizer for the Plume environment following the JaxMARL standard pattern.
Creates animated visualizations of episodes showing:
- Background contamination map
- Agent positions and headings
- Boundary samples collected
- Proximity sensor readings (optional)
- Exclusion radius around crossing points (optional)
- Communication links (optional)
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from typing import Optional, List, Tuple


# Color palette for agents - highly distinct colors
AGENT_COLORS = [
    '#FF0000',  # Red
    '#0000FF',  # Blue  
    '#00CC00',  # Green
    '#FF8000',  # Orange
    '#8000FF',  # Purple
    '#00CCCC',  # Cyan
    '#FF00FF',  # Magenta
    '#996633',  # Brown
    '#FFFF00',  # Yellow
    '#808080',  # Gray
]

# Proximity sensor direction angles (north-oriented, 8 directions)
# Sector 0 = North, 1 = NE, 2 = E, 3 = SE, 4 = S, 5 = SW, 6 = W, 7 = NW
PROXIMITY_ANGLES = np.array([
    np.pi / 2,      # North (up)
    np.pi / 4,      # NE
    0,              # East (right)
    -np.pi / 4,     # SE
    -np.pi / 2,     # South (down)
    -3 * np.pi / 4, # SW
    np.pi,          # West (left)
    3 * np.pi / 4,  # NW
])

AGENT_RADIUS = 8.0
PROXIMITY_HALF_SECTOR_DEG = 22.5
PROXIMITY_COLOR = "#FF3333"
PROXIMITY_BASE_ALPHA = 0.08
PROXIMITY_ALPHA_SCALE = 0.35


class PlumeVisualizer:
    """
    Simple visualizer for the Plume environment following JaxMARL standard pattern.
    """
    
    def __init__(
        self,
        env,
        state_seq: List,
        reward_seq: Optional[List] = None,
        interval: int = 100,
        figsize: Optional[Tuple[float, float]] = None,
        show_proximity_sensors: bool = False,
        show_exclusion_radius: bool = False,
        show_communication: bool = False,
        show_boundary: Optional[bool] = None,
    ):
        """
        Initialize the Plume visualizer.
        
        Args:
            env: The Plume environment instance
            state_seq: List of EnvState objects from episode rollout
            reward_seq: Optional list of rewards per step
            interval: Animation interval in milliseconds
            figsize: Optional figure size (width, height). When omitted, it is
                chosen automatically to match the environment aspect ratio.
            show_proximity_sensors: Whether to visualize proximity sensor readings
            show_exclusion_radius: Whether to show exclusion radius around samples
            show_communication: Whether to draw communication links between agents
            show_boundary: Whether to draw the plume boundary contour. If None,
                defaults to False for dynamic plume environments and True otherwise.
        """
        self.env = env
        self.state_seq = state_seq
        self.reward_seq = reward_seq
        self.interval = interval
        self.figsize = figsize
        self.show_proximity_sensors = show_proximity_sensors
        self.show_exclusion_radius = show_exclusion_radius
        self.show_communication = show_communication
        self._show_boundary = show_boundary

        # For NumPy Plume envs using directory-backed datasets, we may need to
        # load the correct per-episode contamination file for rendering.
        self._viz_data_file_idx: Optional[int] = None
        
        # Get environment properties
        self.map_width = env.map_width
        self.map_height = env.map_height
        self.num_agents = env.num_agents
        self.continuous_mode = getattr(env, "continuous_mode", False)
        if not self.continuous_mode:
            self.continuous_mode = getattr(env, "contamination_mode", "continuous") == "continuous"
        self.binary_threshold = getattr(env, "binary_threshold", 0.5)
        self.boundary_threshold = getattr(env, "boundary_threshold", 0.5)
        self.exclusion_radius = getattr(env, 'exclusion_radius', 30.0)
        self.prox_D_max = getattr(env, 'prox_D_max', 60.0)
        
        # Agent colors
        self.agent_colors = [AGENT_COLORS[i % len(AGENT_COLORS)] for i in range(self.num_agents)]
        
        # Storage for trajectories - will be reset in init()
        self.trajectories = None
        
        # Storage for animation object to prevent garbage collection
        self._anim = None

    def _resolve_show_boundary(self) -> bool:
        if self._show_boundary is not None:
            return bool(self._show_boundary)
        return not bool(getattr(self.env, "dynamic_mode", False))

    def _maybe_load_directory_contamination_data(self, state) -> None:
        """
        Ensure the underlying NumPy PlumeGymEnv has loaded the contamination file
        referenced by `state.data_file_idx` when `data_path` is a directory.
        """
        env = self.env
        if not bool(getattr(env, "data_is_dir", False)):
            return

        data_files = getattr(env, "data_files", None)
        if not data_files:
            return

        data_idx = int(getattr(state, "data_file_idx", getattr(env, "data_file_idx", 0)))
        if not (0 <= data_idx < len(data_files)):
            data_idx = int(np.clip(data_idx, 0, len(data_files) - 1))

        already_loaded = (
            getattr(env, "contamination_data", None) is not None
            and int(getattr(env, "data_file_idx", -1)) == data_idx
        )
        if already_loaded:
            self._viz_data_file_idx = data_idx
            return

        try:
            from jaxmarl.environments.plume.plume_gym import _load_npz_array
        except Exception as exc:  # pragma: no cover - extremely unlikely in-repo
            raise RuntimeError("Failed to import plume_gym data loader for visualization.") from exc

        data_key = str(getattr(env, "data_key", "contamination"))
        contamination_data = _load_npz_array(str(data_files[data_idx]), data_key)

        env.data_file_idx = data_idx
        env.contamination_data = contamination_data
        env.data_length = int(contamination_data.shape[0])
        env.map_height = int(contamination_data.shape[1])
        env.map_width = int(contamination_data.shape[2])
        env.contamination_map = contamination_data[0]
        env.dynamic_mode = bool(getattr(env, "dynamic_mode", False) or env.data_length > 1)

        if hasattr(env, "_maybe_precompute_boundary"):
            try:
                env._maybe_precompute_boundary()
            except Exception:
                pass
        self._viz_data_file_idx = data_idx
        
    def _auto_figsize(self) -> Tuple[float, float]:
        """Choose a figsize that closely matches the map aspect ratio."""
        ratio = float(self.map_width) / float(self.map_height) if self.map_height else 1.0
        target_long_side = 10.0
        min_side = 4.5
        max_side = 12.0

        if ratio >= 1.0:
            width = target_long_side
            height = width / max(ratio, 1e-6)
        else:
            height = target_long_side
            width = height * ratio

        if width < min_side:
            width = min_side
            height = width / max(ratio, 1e-6)
        if height < min_side:
            height = min_side
            width = height * ratio

        if width > max_side:
            width = max_side
            height = width / max(ratio, 1e-6)
        if height > max_side:
            height = max_side
            width = height * ratio

        return float(width), float(height)

    def animate(self, save_fname: Optional[str] = None, view: bool = True):
        """
        Create and optionally save animation.
        
        Args:
            save_fname: Filename to save animation (e.g., 'output.mp4' or 'output.gif')
            view: Whether to display the animation
        """
        # Reset trajectories for fresh animation
        self.trajectories = [[] for _ in range(self.num_agents)]

        # If using the NumPy env with directory-backed dynamic datasets, load the
        # correct episode file before we query `get_contamination_map()`.
        if len(self.state_seq) > 0:
            self._maybe_load_directory_contamination_data(self.state_seq[0])
            # Refresh sizes in case the loaded file defines the final dimensions.
            self.map_width = self.env.map_width
            self.map_height = self.env.map_height
        figsize = self.figsize if self.figsize is not None else self._auto_figsize()
        show_boundary = self._resolve_show_boundary()

        # Scale visual elements with environment size (data coordinates + linewidths/markers).
        min_dim = float(min(self.map_width, self.map_height))
        agent_radius = float(np.clip(min_dim * 0.006, 6.0, 18.0))
        agent_radius = float(min(agent_radius, float(self.prox_D_max) * 0.25))
        style_scale = float(np.clip(agent_radius / AGENT_RADIUS, 0.8, 2.0))
        heading_len = float(1.9 * agent_radius)
        inner_padding = float(2.0 * style_scale)

        agent_edge_lw = float(1.5 * style_scale)
        heading_lw = float(3.0 * style_scale)
        trail_lw = float(2.0 * style_scale)
        boundary_lw = float(2.0 * style_scale)
        sample_size = float(80.0 * (style_scale**2))
        sample_lw = float(2.0 * style_scale)
        exclusion_lw = float(1.0 * style_scale)
        comm_lw = float(0.7 * style_scale)
        prox_range_lw = float(1.0 * style_scale)
        prox_wedge_lw = float(0.6 * style_scale)

        # Create figure and axis
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.06, top=0.92)
        ax.set_xlim(0, self.map_width)
        ax.set_ylim(0, self.map_height)
        ax.set_aspect('equal')
        ax.set_title('Plume Environment', fontsize=14)
        
        # Draw contamination map
        if len(self.state_seq) > 0:
            init_state = self.state_seq[0]
            data_idx = int(getattr(init_state, "data_file_idx", 0))
            try:
                contam_map = np.array(self.env.get_contamination_map(int(init_state.step), data_idx))
            except TypeError:
                contam_map = np.array(self.env.get_contamination_map(int(init_state.step)))
        else:
            try:
                contam_map = np.array(self.env.get_contamination_map(0, 0))
            except TypeError:
                contam_map = np.array(self.env.get_contamination_map(0))

        display_map = (
            contam_map
            if self.continuous_mode
            else (contam_map >= self.binary_threshold).astype(np.float32)
        )
        map_im = ax.imshow(
            display_map,
            extent=[0, self.map_width, 0, self.map_height],
            origin='lower',
            cmap='RdYlGn_r' if self.continuous_mode else 'Greys',
            alpha=0.6,
            vmin=0,
            vmax=1,
        )
        
        if show_boundary:
            contour_level = self.boundary_threshold if self.continuous_mode else self.binary_threshold
            ax.contour(
                contam_map,
                levels=[contour_level],
                colors="yellow",
                linewidths=boundary_lw,
                alpha=0.8,
                extent=[0, self.map_width, 0, self.map_height],
                origin="lower",
            )
        
        # Initialize artists
        agent_circles = []
        agent_trails = []
        
        # Use line markers for heading instead of arrows (more efficient for animation)
        agent_heading_lines = []
        
        # Proximity sensor wedges (8 per agent if enabled)
        proximity_wedges = []
        proximity_range_circles = []

        # Communication links between agents (optional)
        comm_pairs = []
        comm_lines = []
        
        for i in range(self.num_agents):
            # Agent body
            circle = patches.Circle(
                (0, 0),
                agent_radius,
                facecolor=self.agent_colors[i],
                alpha=0.8,
                zorder=10,
                edgecolor='white',
                linewidth=agent_edge_lw,
            )
            ax.add_patch(circle)
            agent_circles.append(circle)
            
            # Agent heading line (more efficient than arrows for animation)
            heading_line, = ax.plot([], [], '-', color=self.agent_colors[i], 
                                   linewidth=heading_lw, zorder=11, solid_capstyle='round')
            agent_heading_lines.append(heading_line)
            
            # Agent trail
            trail, = ax.plot([], [], '-', color=self.agent_colors[i], 
                           alpha=0.4, linewidth=trail_lw, zorder=5)
            agent_trails.append(trail)
            
            # Proximity sensor wedges (8 directions per agent)
            if self.show_proximity_sensors:
                outer = float(self.prox_D_max)
                inner = float(min(outer, agent_radius + inner_padding))
                width = max(outer - inner, 1.0)

                range_circle = patches.Circle(
                    (0, 0),
                    outer,
                    fill=False,
                    edgecolor=PROXIMITY_COLOR,
                    linewidth=prox_range_lw,
                    alpha=0.35,
                    zorder=6,
                )
                range_circle.set_visible(False)
                ax.add_patch(range_circle)
                proximity_range_circles.append(range_circle)

                agent_wedges = []
                for sector_idx in range(8):
                    center_deg = float(np.degrees(PROXIMITY_ANGLES[sector_idx]))
                    wedge = patches.Wedge(
                        (0, 0),
                        outer,
                        center_deg - PROXIMITY_HALF_SECTOR_DEG,
                        center_deg + PROXIMITY_HALF_SECTOR_DEG,
                        width=width,
                        facecolor=PROXIMITY_COLOR,
                        edgecolor=PROXIMITY_COLOR,
                        linewidth=prox_wedge_lw,
                        alpha=PROXIMITY_BASE_ALPHA,
                        zorder=6,
                    )
                    wedge.set_visible(False)
                    ax.add_patch(wedge)
                    agent_wedges.append(wedge)
                proximity_wedges.append(agent_wedges)

        if self.show_communication:
            for agent_i in range(self.num_agents):
                for agent_j in range(agent_i + 1, self.num_agents):
                    line, = ax.plot(
                        [],
                        [],
                        "-",
                        color="white",
                        alpha=0.35,
                        linewidth=comm_lw,
                        zorder=7,
                    )
                    line.set_visible(False)
                    comm_lines.append(line)
                    comm_pairs.append((agent_i, agent_j))
        
        # Sample markers
        sample_scatter = ax.scatter(
            [],
            [],
            s=sample_size,
            c='lime',
            marker='x',
            linewidths=sample_lw,
            zorder=15,
            alpha=0.9,
        )
        
        # Exclusion radius circles (will be dynamically added)
        exclusion_circles = []
        
        # Info text
        info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                           fontsize=10, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Legend (proxy artists): boundary + communication links (no agents)
        legend_handles = []
        if show_boundary:
            legend_handles.append(Line2D([0], [0], color="yellow", linewidth=boundary_lw, label="Boundary"))
        if self.show_communication:
            legend_handles.append(
                Line2D([0], [0], color="white", linewidth=comm_lw, alpha=0.35, label="Communication"),
            )
        if legend_handles:
            ax.legend(handles=legend_handles, loc="upper right")
        
        # Store artists for updating
        artists = {
            'circles': agent_circles,
            'heading_lines': agent_heading_lines,
            'trails': agent_trails,
            'sample_scatter': sample_scatter,
            'info_text': info_text,
            'exclusion_circles': exclusion_circles,
            'proximity_wedges': proximity_wedges,
            'proximity_range_circles': proximity_range_circles,
            'comm_lines': comm_lines,
            'ax': ax,
        }

        def init():
            """Initialize animation."""
            # Reset trajectories
            for i in range(self.num_agents):
                self.trajectories[i] = []
            
            for trail in agent_trails:
                trail.set_data([], [])
            for heading_line in agent_heading_lines:
                heading_line.set_data([], [])
            if self.show_proximity_sensors:
                for circle in proximity_range_circles:
                    circle.set_visible(False)
                for agent_wedges in proximity_wedges:
                    for wedge in agent_wedges:
                        wedge.set_visible(False)
                        wedge.set_alpha(PROXIMITY_BASE_ALPHA)
            if self.show_communication:
                for line in comm_lines:
                    line.set_data([], [])
                    line.set_visible(False)
            sample_scatter.set_offsets(np.empty((0, 2)))
            info_text.set_text('')
            
            # Remove any existing exclusion circles
            for circle in artists['exclusion_circles']:
                circle.remove()
            artists['exclusion_circles'] = []
            
            init_artists = agent_circles + agent_trails + agent_heading_lines + [sample_scatter, info_text]
            if self.show_exclusion_radius:
                init_artists = list(init_artists) + artists['exclusion_circles']
            if self.show_proximity_sensors:
                init_artists = list(init_artists) + proximity_range_circles
                for agent_wedges in proximity_wedges:
                    init_artists = list(init_artists) + agent_wedges
            if self.show_communication:
                init_artists = list(init_artists) + comm_lines
            return init_artists
        
        def update(frame):
            """Update animation frame."""
            if frame >= len(self.state_seq):
                empty_artists = agent_circles + agent_trails + agent_heading_lines + [sample_scatter, info_text]
                if self.show_proximity_sensors:
                    empty_artists = list(empty_artists) + proximity_range_circles
                    for agent_wedges in proximity_wedges:
                        empty_artists = list(empty_artists) + agent_wedges
                if self.show_communication:
                    empty_artists = list(empty_artists) + comm_lines
                return empty_artists
            
            state = self.state_seq[frame]
            self._maybe_load_directory_contamination_data(state)

            if getattr(self.env, "dynamic_mode", False):
                data_idx = int(getattr(state, "data_file_idx", 0))
                try:
                    contam_map = np.array(self.env.get_contamination_map(int(state.step), data_idx))
                except TypeError:
                    contam_map = np.array(self.env.get_contamination_map(int(state.step)))
                display_map = (
                    contam_map
                    if self.continuous_mode
                    else (contam_map >= self.binary_threshold).astype(np.float32)
                )
                map_im.set_data(display_map)

            active_samples, sample_count = self._get_active_samples(state)
            
            # Update agent positions
            for i in range(self.num_agents):
                pos = state.pos[i]
                heading = state.heading[i]
                
                x, y = float(pos[0]), float(pos[1])
                h = float(heading)
                
                # Update circle position
                agent_circles[i].center = (x, y)
                
                # Update heading line (from center pointing in heading direction)
                dx = heading_len * np.cos(h)
                dy = heading_len * np.sin(h)
                agent_heading_lines[i].set_data([x, x + dx], [y, y + dy])
                
                # Update trail
                self.trajectories[i].append([x, y])
                trail_array = np.array(self.trajectories[i])
                agent_trails[i].set_data(trail_array[:, 0], trail_array[:, 1])
                
                # Update proximity sensors if enabled
                if self.show_proximity_sensors:
                    proximity_range_circles[i].center = (x, y)
                    proximity_range_circles[i].set_visible(True)

                    proximity_readings = self._compute_proximity_readings(
                        np.array([x, y]),
                        active_samples
                    )
                    
                    for sector_idx in range(8):
                        prox_val = float(proximity_readings[sector_idx])
                        wedge = proximity_wedges[i][sector_idx]
                        wedge.set_center((x, y))
                        wedge.set_visible(True)
                        wedge.set_alpha(PROXIMITY_BASE_ALPHA + PROXIMITY_ALPHA_SCALE * prox_val)

            if self.show_communication and hasattr(state, "comm_mask"):
                positions = np.asarray(state.pos, dtype=np.float32)
                comm_mask = np.asarray(state.comm_mask, dtype=bool)
                comm_radius = float(getattr(self.env, "comm_radius", np.inf))
                others_all = bool(getattr(self.env, "others_all", False))
                for line, (agent_i, agent_j) in zip(comm_lines, comm_pairs):
                    if others_all:
                        connected = True
                    else:
                        dx = float(positions[agent_i, 0] - positions[agent_j, 0])
                        dy = float(positions[agent_i, 1] - positions[agent_j, 1])
                        dist = float(np.hypot(dx, dy))
                        connected = (dist <= comm_radius) and bool(comm_mask[agent_i, agent_j])
                    if connected:
                        line.set_data(
                            [float(positions[agent_i, 0]), float(positions[agent_j, 0])],
                            [float(positions[agent_i, 1]), float(positions[agent_j, 1])],
                        )
                        line.set_visible(True)
                    else:
                        line.set_data([], [])
                        line.set_visible(False)
            elif self.show_communication:
                for line in comm_lines:
                    line.set_data([], [])
                    line.set_visible(False)
            
            # Update samples
            if sample_count > 0:
                sample_scatter.set_offsets(active_samples[:, :2])
                
                # Update exclusion radius circles if enabled
                if self.show_exclusion_radius:
                    # Remove old circles
                    for circle in artists['exclusion_circles']:
                        circle.remove()
                    artists['exclusion_circles'] = []
                    
                    # Add new circles for each sample
                    for j in range(sample_count):
                        sx, sy = float(active_samples[j, 0]), float(active_samples[j, 1])
                        excl_circle = patches.Circle(
                            (sx, sy), self.exclusion_radius,
                            fill=False, edgecolor='cyan', linewidth=exclusion_lw,
                            linestyle='--', alpha=0.5, zorder=14
                        )
                        artists['ax'].add_patch(excl_circle)
                        artists['exclusion_circles'].append(excl_circle)
            else:
                sample_scatter.set_offsets(np.empty((0, 2)))
                # Remove exclusion circles if no samples
                if self.show_exclusion_radius:
                    for circle in artists['exclusion_circles']:
                        circle.remove()
                    artists['exclusion_circles'] = []
            
            # Update info text
            if self.reward_seq and frame > 0 and frame <= len(self.reward_seq):
                cumulative_reward = sum(self.reward_seq[:frame])
                info_text.set_text(f'Step: {frame}\nSamples: {sample_count}\nReward: {cumulative_reward:.2f}')
            else:
                info_text.set_text(f'Step: {frame}\nSamples: {sample_count}')
            
            # Collect all artists for return (needed for blit=False)
            all_artists = (agent_circles + agent_trails + agent_heading_lines + 
                          [sample_scatter, info_text] + artists['exclusion_circles'])
            if self.show_communication:
                all_artists = list(all_artists) + comm_lines
            if self.show_proximity_sensors:
                all_artists = list(all_artists) + proximity_range_circles
                for agent_wedges in proximity_wedges:
                    all_artists = list(all_artists) + agent_wedges
            
            return all_artists
        
        # Create animation
        anim = animation.FuncAnimation(
            fig,
            update,
            init_func=init,
            frames=len(self.state_seq),
            interval=self.interval,
            blit=False,  # Cannot blit with dynamic artist addition
            repeat=True
        )
        
        # Store animation and figure to prevent garbage collection
        self._anim = anim
        self._fig = fig
        
        # Save if requested
        if save_fname:
            print(f"Saving animation to {save_fname}...")
            if save_fname.endswith('.gif'):
                writer = animation.PillowWriter(fps=1000/self.interval)
            else:
                writer = animation.FFMpegWriter(fps=1000/self.interval, bitrate=2000)
            anim.save(save_fname, writer=writer)
            print("Animation saved!")
        
        # Show if requested
        if view:
            plt.show()
        elif not save_fname:
            # If not viewing and not saving, we need to do something with the animation
            # to prevent the "deleted without rendering" warning. 
            # Just grab one frame to "render" it silently.
            try:
                anim._init_draw()
            except Exception:
                pass
        
        # Note: Don't close the figure here - caller can close if needed
        # by accessing visualizer._fig and calling plt.close(visualizer._fig)
        
        return anim
    
    def _get_active_samples(self, state):
        """Return active samples and count, accounting for sample longevity."""
        samples = np.array(state.samples)
        if hasattr(state, 'sample_times'):
            sample_times = np.array(state.sample_times)
            if getattr(self.env, "use_sample_aging", False):
                step = int(state.step)
                active = (sample_times >= 0) & ((step - sample_times) <= self.env.sample_max_age)
            else:
                active = sample_times >= 0
            samples = samples[active]
            return samples, samples.shape[0]
        sample_count = int(getattr(state, 'sample_count', 0))
        return samples[:sample_count], sample_count

    def _compute_proximity_readings(
        self,
        agent_pos: np.ndarray,
        samples: np.ndarray,
    ) -> np.ndarray:
        """
        Compute 8-directional proximity sensor readings.
        
        Args:
            agent_pos: Agent position (2,)
            samples: Active samples array (N, 3)
            
        Returns:
            Array of shape (8,) with proximity values in each direction.
        """
        proximity = np.zeros(8, dtype=np.float32)
        
        for sample_pos in samples[:, :2]:
            
            dx = sample_pos[0] - agent_pos[0]
            dy = sample_pos[1] - agent_pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            
            if dist > self.prox_D_max:
                continue
            
            # Calculate sector (0-7, north-oriented)
            # Sector 0 = North, 1 = NE, 2 = E, etc.
            angle = np.arctan2(dx, dy)  # North = 0
            angle_deg = np.degrees(angle) % 360
            sector = int((angle_deg + 22.5) / 45.0) % 8
            
            prox_val = 1.0 - min(dist / self.prox_D_max, 1.0)
            proximity[sector] = max(proximity[sector], prox_val)
        
        return proximity
