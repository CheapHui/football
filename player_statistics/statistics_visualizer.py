import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
import os

# Optional cv2 import for video overlays
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

class StatisticsVisualizer:
    """
    Visualizes player statistics including heat maps, charts, and overlays.
    """

    def __init__(self, field_length=105.0, field_width=68.0, output_dir='output_stats'):
        """
        Args:
            field_length: Field length in meters (default 105m)
            field_width: Field width in meters (default 68m)
            output_dir: Directory to save visualizations
        """
        self.field_length = field_length
        self.field_width = field_width
        self.output_dir = output_dir

        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f'{output_dir}/heat_maps', exist_ok=True)
        os.makedirs(f'{output_dir}/charts', exist_ok=True)
        os.makedirs(f'{output_dir}/overlays', exist_ok=True)

        # Color schemes
        self.team_colors = {
            1: '#FF0000',  # Red
            2: '#0000FF'   # Blue
        }

    def draw_field(self, ax, field_color='#2d5016', line_color='white'):
        """
        Draw a football field on matplotlib axes.

        Args:
            ax: Matplotlib axes object
            field_color: Color of the field
            line_color: Color of the field lines
        """
        # Set field background
        ax.set_facecolor(field_color)
        ax.set_xlim(0, self.field_length)
        ax.set_ylim(0, self.field_width)
        ax.set_aspect('equal')

        # Field boundaries
        ax.plot([0, self.field_length], [0, 0], color=line_color, linewidth=2)
        ax.plot([0, self.field_length], [self.field_width, self.field_width], color=line_color, linewidth=2)
        ax.plot([0, 0], [0, self.field_width], color=line_color, linewidth=2)
        ax.plot([self.field_length, self.field_length], [0, self.field_width], color=line_color, linewidth=2)

        # Halfway line
        ax.plot([self.field_length/2, self.field_length/2], [0, self.field_width],
                color=line_color, linewidth=2)

        # Center circle
        center_circle = Circle((self.field_length/2, self.field_width/2), 9.15,
                               fill=False, color=line_color, linewidth=2)
        ax.add_patch(center_circle)

        # Center spot
        ax.plot(self.field_length/2, self.field_width/2, 'o', color=line_color, markersize=3)

        # Penalty areas
        # Left penalty area
        penalty_area_left = Rectangle((0, (self.field_width - 40.32)/2), 16.5, 40.32,
                                      fill=False, color=line_color, linewidth=2)
        ax.add_patch(penalty_area_left)

        # Right penalty area
        penalty_area_right = Rectangle((self.field_length - 16.5, (self.field_width - 40.32)/2),
                                       16.5, 40.32, fill=False, color=line_color, linewidth=2)
        ax.add_patch(penalty_area_right)

        # Goal areas
        # Left goal area
        goal_area_left = Rectangle((0, (self.field_width - 18.32)/2), 5.5, 18.32,
                                   fill=False, color=line_color, linewidth=2)
        ax.add_patch(goal_area_left)

        # Right goal area
        goal_area_right = Rectangle((self.field_length - 5.5, (self.field_width - 18.32)/2),
                                    5.5, 18.32, fill=False, color=line_color, linewidth=2)
        ax.add_patch(goal_area_right)

        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])

    def generate_heat_map(self, player_stats, player_id, save_path=None):
        """
        Generate heat map visualization for a player.

        Args:
            player_stats: Player statistics dictionary
            player_id: Player ID
            save_path: Path to save the heat map image

        Returns:
            str: Path to saved heat map image
        """
        if 'positional_advanced' not in player_stats:
            return None

        positional = player_stats['positional_advanced']
        heat_map_data = np.array(positional['heat_map'])

        if heat_map_data.size == 0:
            return None

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))

        # Draw field
        self.draw_field(ax)

        # Overlay heat map
        heat_map_rows = positional['heat_map_shape']['rows']
        heat_map_cols = positional['heat_map_shape']['cols']

        # Create extent for imshow
        extent = [0, self.field_length, 0, self.field_width]

        # Plot heat map with transparency
        im = ax.imshow(heat_map_data, extent=extent, origin='lower',
                      cmap='hot', alpha=0.6, aspect='auto', interpolation='gaussian')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
        cbar.set_label('Time Spent (%)', rotation=270, labelpad=20, fontsize=10)

        # Add title
        team = player_stats.get('team', 'Unknown')
        team_name = f"Team {team}"
        ax.set_title(f'Player {player_id} ({team_name}) - Position Heat Map',
                    fontsize=14, fontweight='bold', pad=20)

        # Add average position marker
        avg_pos = positional['avg_position']
        if avg_pos:
            ax.plot(avg_pos['x'], avg_pos['y'], 'w*', markersize=20,
                   markeredgecolor='black', markeredgewidth=1.5, label='Avg Position')
            ax.legend(loc='upper right', fontsize=10)

        # Save figure
        if save_path is None:
            save_path = f'{self.output_dir}/heat_maps/player_{player_id}_heatmap.png'

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def generate_speed_distribution_chart(self, player_stats, player_id, save_path=None):
        """
        Generate speed distribution chart for a player.

        Args:
            player_stats: Player statistics dictionary
            player_id: Player ID
            save_path: Path to save the chart

        Returns:
            str: Path to saved chart image
        """
        if 'movement' not in player_stats:
            return None

        movement = player_stats['movement']
        time_dist = movement['time_distribution']

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Data
        categories = ['Walking\n(<7 km/h)', 'Jogging\n(7-15 km/h)',
                     'Running\n(15-20 km/h)', 'Sprinting\n(>24 km/h)']
        values = [
            time_dist['walking'],
            time_dist['jogging'],
            time_dist['running'],
            time_dist['sprinting']
        ]
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

        # Create bar chart
        bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.5)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Styling
        ax.set_ylabel('Time Distribution (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Player {player_id} - Speed Distribution', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(values) * 1.15 if max(values) > 0 else 100)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # Save figure
        if save_path is None:
            save_path = f'{self.output_dir}/charts/player_{player_id}_speed_distribution.png'

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def generate_player_comparison_chart(self, all_stats, metric='total_distance_m', top_n=10, save_path=None):
        """
        Generate comparison chart for a specific metric across players.

        Args:
            all_stats: All player statistics
            metric: Metric to compare
            top_n: Number of top players to show
            save_path: Path to save the chart

        Returns:
            str: Path to saved chart image
        """
        # Extract metric values
        player_data = []
        for player_id, stats in all_stats['players'].items():
            if metric == 'total_distance_m':
                value = stats['movement']['total_distance_m']
            elif metric == 'top_speed_kmh':
                value = stats['movement']['top_speed_kmh']
            elif metric == 'pass_accuracy_pct':
                value = stats['passing']['pass_accuracy_pct']
            elif metric == 'sprint_count':
                value = stats['movement']['sprint_count']
            else:
                continue

            team = stats.get('team', 0)
            player_data.append((player_id, value, team))

        # Sort by value
        player_data.sort(key=lambda x: x[1], reverse=True)
        player_data = player_data[:top_n]

        if not player_data:
            return None

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Prepare data
        player_ids = [f"Player {p[0]}" for p in player_data]
        values = [p[1] for p in player_data]
        teams = [p[2] for p in player_data]
        colors_list = [self.team_colors.get(t, '#888888') for t in teams]

        # Create horizontal bar chart
        bars = ax.barh(player_ids, values, color=colors_list, edgecolor='black', linewidth=1.5)

        # Add value labels
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f'{value:.1f}', ha='left', va='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Styling
        metric_labels = {
            'total_distance_m': 'Total Distance (m)',
            'top_speed_kmh': 'Top Speed (km/h)',
            'pass_accuracy_pct': 'Pass Accuracy (%)',
            'sprint_count': 'Sprint Count'
        }
        ax.set_xlabel(metric_labels.get(metric, metric), fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Players - {metric_labels.get(metric, metric)}',
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # Reverse y-axis to show highest at top
        ax.invert_yaxis()

        # Save figure
        if save_path is None:
            save_path = f'{self.output_dir}/charts/comparison_{metric}.png'

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def generate_team_comparison(self, all_stats, save_path=None):
        """
        Generate team comparison visualization.

        Args:
            all_stats: All statistics including team stats
            save_path: Path to save the chart

        Returns:
            str: Path to saved chart image
        """
        team1 = all_stats['teams'].get(1)
        team2 = all_stats['teams'].get(2)

        if not team1 or not team2:
            return None

        # Create figure with subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Metrics to compare
        metrics = [
            ('avg_distance_per_player_m', 'Avg Distance per Player (m)'),
            ('total_sprints', 'Total Sprints'),
            ('avg_touches_per_player', 'Avg Ball Touches per Player')
        ]

        for idx, (metric, label) in enumerate(metrics):
            ax = axes[idx]

            team1_value = team1.get(metric, 0)
            team2_value = team2.get(metric, 0)

            teams = ['Team 1', 'Team 2']
            values = [team1_value, team2_value]
            colors = [self.team_colors[1], self.team_colors[2]]

            bars = ax.bar(teams, values, color=colors, edgecolor='black', linewidth=2, alpha=0.7)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

            ax.set_ylabel(label, fontsize=11, fontweight='bold')
            ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

        plt.suptitle('Team Performance Comparison', fontsize=16, fontweight='bold')

        # Save figure
        if save_path is None:
            save_path = f'{self.output_dir}/charts/team_comparison.png'

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def create_stats_overlay(self, frame, player_stats, position=(20, 50)):
        """
        Create statistics overlay on video frame.

        Args:
            frame: Video frame (numpy array)
            player_stats: Player statistics dictionary
            position: (x, y) position for overlay

        Returns:
            numpy.ndarray: Frame with overlay
        """
        if not CV2_AVAILABLE:
            raise ImportError("cv2 (opencv-python) is required for video overlays. Install with: pip install opencv-python")

        overlay = frame.copy()
        x, y = position

        # Background box
        cv2.rectangle(overlay, (x-10, y-10), (x+350, y+180), (0, 0, 0), -1)
        cv2.rectangle(overlay, (x-10, y-10), (x+350, y+180), (255, 255, 255), 2)

        # Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        color = (255, 255, 255)

        # Title
        cv2.putText(overlay, f"Player {player_stats['player_id']} Stats",
                   (x, y+15), font, 0.6, (0, 255, 255), 2)

        # Stats
        stats_text = [
            f"Distance: {player_stats['movement']['total_distance_m']:.1f} m",
            f"Top Speed: {player_stats['movement']['top_speed_kmh']:.1f} km/h",
            f"Sprints: {player_stats['movement']['sprint_count']}",
            f"Ball Touches: {player_stats['ball_interaction']['touches']}",
            f"Passes: {player_stats['passing']['passes_attempted']}",
            f"Pass Accuracy: {player_stats['passing']['pass_accuracy_pct']:.1f}%"
        ]

        y_offset = y + 40
        for text in stats_text:
            cv2.putText(overlay, text, (x, y_offset), font, font_scale, color, thickness)
            y_offset += 22

        # Blend overlay
        alpha = 0.8
        result = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        return result
