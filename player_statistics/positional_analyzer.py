import numpy as np
from collections import defaultdict

class PositionalAnalyzer:
    """
    Analyzes player positioning patterns on the field.
    Creates heat maps, tracks field zones, and calculates positional metrics.
    """

    def __init__(self, field_length=105.0, field_width=68.0, grid_cells_x=15, grid_cells_y=10):
        """
        Args:
            field_length: Field length in meters (default 105m)
            field_width: Field width in meters (default 68m)
            grid_cells_x: Number of horizontal grid cells for heat map (default 15)
            grid_cells_y: Number of vertical grid cells for heat map (default 10)
        """
        self.field_length = field_length
        self.field_width = field_width
        self.grid_cells_x = grid_cells_x
        self.grid_cells_y = grid_cells_y

        # Calculate cell dimensions
        self.cell_width = field_length / grid_cells_x
        self.cell_height = field_width / grid_cells_y

        # Field zones (thirds of the pitch)
        self.DEFENSIVE_ZONE = field_length / 3      # 0-35m
        self.MIDDLE_ZONE = 2 * field_length / 3     # 35-70m
        # Attacking zone: 70-105m

        # Player positional data
        self.player_data = defaultdict(lambda: {
            'positions': [],                    # List of (x, y) positions
            'heat_map': np.zeros((grid_cells_y, grid_cells_x)),  # Grid of position frequency
            'zone_frames': {
                'defensive': 0,
                'middle': 0,
                'attacking': 0
            },
            'total_frames': 0,
            'team': None
        })

    def update(self, player_id, player_info, frame_num):
        """
        Update positional statistics for a player.

        Args:
            player_id: Player ID
            player_info: Player track info for current frame
            frame_num: Current frame number
        """
        position = player_info.get('position_transformed')
        team = player_info.get('team')

        if position is None:
            return

        x, y = position

        # Validate position is within field bounds
        if x < 0 or x > self.field_length or y < 0 or y > self.field_width:
            return

        data = self.player_data[player_id]

        # Store team info
        if data['team'] is None:
            data['team'] = team

        # Store position
        data['positions'].append((x, y))
        data['total_frames'] += 1

        # Update heat map
        grid_x = int(x / self.cell_width)
        grid_y = int(y / self.cell_height)

        # Ensure indices are within bounds
        grid_x = min(grid_x, self.grid_cells_x - 1)
        grid_y = min(grid_y, self.grid_cells_y - 1)

        data['heat_map'][grid_y, grid_x] += 1

        # Update field zone tracking
        if x < self.DEFENSIVE_ZONE:
            data['zone_frames']['defensive'] += 1
        elif x < self.MIDDLE_ZONE:
            data['zone_frames']['middle'] += 1
        else:
            data['zone_frames']['attacking'] += 1

    def finalize(self):
        """
        Finalize positional statistics for all players.

        Returns:
            dict: Positional statistics per player
        """
        stats = {}

        for player_id, data in self.player_data.items():
            if not data['positions']:
                continue

            positions = np.array(data['positions'])

            # Calculate average position (centroid)
            avg_x = np.mean(positions[:, 0])
            avg_y = np.mean(positions[:, 1])

            # Calculate position variance (how much player roams)
            variance_x = np.var(positions[:, 0])
            variance_y = np.var(positions[:, 1])
            position_variance = np.sqrt(variance_x + variance_y)

            # Normalize heat map (convert to percentages)
            heat_map_normalized = (data['heat_map'] / data['total_frames']) * 100

            # Calculate zone percentages
            total_frames = data['total_frames']
            defensive_pct = (data['zone_frames']['defensive'] / total_frames) * 100 if total_frames > 0 else 0
            middle_pct = (data['zone_frames']['middle'] / total_frames) * 100 if total_frames > 0 else 0
            attacking_pct = (data['zone_frames']['attacking'] / total_frames) * 100 if total_frames > 0 else 0

            # Calculate distance from goals
            # Team 1 defends left goal (x=0), Team 2 defends right goal (x=105)
            if data['team'] == 1:
                avg_distance_from_own_goal = avg_x
                avg_distance_from_opponent_goal = self.field_length - avg_x
            else:
                avg_distance_from_own_goal = self.field_length - avg_x
                avg_distance_from_opponent_goal = avg_x

            # Calculate field coverage
            unique_cells = np.count_nonzero(data['heat_map'])
            total_cells = self.grid_cells_x * self.grid_cells_y
            field_coverage_pct = (unique_cells / total_cells) * 100

            stats[player_id] = {
                'avg_position': {
                    'x': float(avg_x),
                    'y': float(avg_y)
                },
                'position_variance': float(position_variance),
                'heat_map': heat_map_normalized.tolist(),  # Convert to list for JSON serialization
                'heat_map_shape': {
                    'rows': self.grid_cells_y,
                    'cols': self.grid_cells_x
                },
                'zone_distribution': {
                    'defensive_third_pct': float(defensive_pct),
                    'middle_third_pct': float(middle_pct),
                    'attacking_third_pct': float(attacking_pct)
                },
                'distance_metrics': {
                    'avg_distance_from_own_goal_m': float(avg_distance_from_own_goal),
                    'avg_distance_from_opponent_goal_m': float(avg_distance_from_opponent_goal)
                },
                'field_coverage_pct': float(field_coverage_pct),
                'total_positions_tracked': len(data['positions'])
            }

        return stats

    def get_heat_map(self, player_id):
        """
        Get heat map data for a specific player.

        Args:
            player_id: Player ID

        Returns:
            numpy.ndarray: Heat map grid (normalized to percentages)
        """
        if player_id not in self.player_data:
            return None

        data = self.player_data[player_id]
        total_frames = data['total_frames']

        if total_frames == 0:
            return None

        # Return normalized heat map
        return (data['heat_map'] / total_frames) * 100

    def get_position_density(self, player_id, zone='all'):
        """
        Get position density for a player in a specific zone.

        Args:
            player_id: Player ID
            zone: 'all', 'defensive', 'middle', or 'attacking'

        Returns:
            dict: Position density information
        """
        if player_id not in self.player_data:
            return None

        data = self.player_data[player_id]
        positions = np.array(data['positions'])

        if zone != 'all':
            # Filter positions by zone
            if zone == 'defensive':
                mask = positions[:, 0] < self.DEFENSIVE_ZONE
            elif zone == 'middle':
                mask = (positions[:, 0] >= self.DEFENSIVE_ZONE) & (positions[:, 0] < self.MIDDLE_ZONE)
            elif zone == 'attacking':
                mask = positions[:, 0] >= self.MIDDLE_ZONE
            else:
                return None

            positions = positions[mask]

        if len(positions) == 0:
            return None

        return {
            'zone': zone,
            'position_count': len(positions),
            'avg_x': float(np.mean(positions[:, 0])),
            'avg_y': float(np.mean(positions[:, 1])),
            'variance': float(np.sqrt(np.var(positions[:, 0]) + np.var(positions[:, 1])))
        }

    def get_team_heat_map(self, team_id):
        """
        Get aggregated heat map for entire team.

        Args:
            team_id: Team ID (1 or 2)

        Returns:
            numpy.ndarray: Aggregated heat map for team
        """
        team_heat_map = np.zeros((self.grid_cells_y, self.grid_cells_x))
        team_total_frames = 0

        for player_id, data in self.player_data.items():
            if data['team'] == team_id:
                team_heat_map += data['heat_map']
                team_total_frames += data['total_frames']

        if team_total_frames == 0:
            return None

        # Normalize
        return (team_heat_map / team_total_frames) * 100

    def get_position_history(self, player_id, max_positions=None):
        """
        Get position history for a player (for trajectory visualization).

        Args:
            player_id: Player ID
            max_positions: Maximum number of positions to return (None for all)

        Returns:
            list: List of (x, y) positions
        """
        if player_id not in self.player_data:
            return []

        positions = self.player_data[player_id]['positions']

        if max_positions and len(positions) > max_positions:
            # Sample evenly from positions
            indices = np.linspace(0, len(positions) - 1, max_positions, dtype=int)
            return [positions[i] for i in indices]

        return positions
