import numpy as np
from collections import defaultdict

class TacticalAnalyzer:
    """
    Analyzes tactical aspects of player performance.
    Tracks defensive actions, pressing, off-ball runs, and team cohesion.
    """

    def __init__(self, frame_rate=24, field_length=105.0):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
            field_length: Field length in meters (default 105m)
        """
        self.frame_rate = frame_rate
        self.field_length = field_length

        # Tactical thresholds
        self.DEFENSIVE_ZONE = field_length / 3          # 0-35m
        self.PRESSING_DISTANCE = 10.0                   # meters - close to opponent
        self.HIGH_SPEED_THRESHOLD = 20.0                # km/h - for off-ball runs
        self.COHESION_SAMPLE_INTERVAL = 10              # frames between cohesion samples

        # Player tactical data
        self.player_data = defaultdict(lambda: {
            'defensive_actions': 0,             # Times in defensive zone when opponent has ball
            'pressing_distance_total': 0.0,     # Sum of distances when pressing
            'pressing_instances': 0,            # Number of pressing instances
            'off_ball_runs': 0,                 # High-speed runs without ball
            'off_ball_run_distance': 0.0,       # Distance covered in off-ball runs
            'teammate_distances': [],           # Distances to nearest teammate
            'forward_runs': 0,                  # Runs towards opponent goal
            'defensive_recoveries': 0,          # Regaining possession in defensive zone
            'team': None,
            'prev_position': None,
            'prev_had_ball': False,
            'in_off_ball_run': False,
            'off_ball_run_start': None
        })

        # Match-level tactical data
        self.match_data = {
            'total_frames': 0,
            'team_possession': {1: 0, 2: 0}
        }

    def update(self, frame_num, players_in_frame, team_ball_control):
        """
        Update tactical statistics for current frame.

        Args:
            frame_num: Current frame number
            players_in_frame: Dict of player_id -> player_info for this frame
            team_ball_control: Team currently in possession (1, 2, or -1)
        """
        self.match_data['total_frames'] = frame_num + 1

        # Track team possession
        if team_ball_control in [1, 2]:
            self.match_data['team_possession'][team_ball_control] += 1

        # Group players by team
        team_players = {1: {}, 2: {}}
        for player_id, player_info in players_in_frame.items():
            team = player_info.get('team')
            if team in [1, 2]:
                team_players[team][player_id] = player_info

        # Analyze each player
        for player_id, player_info in players_in_frame.items():
            position = player_info.get('position_transformed')
            has_ball = player_info.get('has_ball', False)
            team = player_info.get('team')
            speed = player_info.get('speed', 0.0)

            if position is None or team not in [1, 2]:
                continue

            x, y = position
            data = self.player_data[player_id]

            # Store team info
            if data['team'] is None:
                data['team'] = team

            # 1. Defensive Actions (in defensive zone when opponent has ball)
            opponent_team = 2 if team == 1 else 1
            in_defensive_zone = self._is_in_defensive_zone(x, team)

            if in_defensive_zone and team_ball_control == opponent_team:
                data['defensive_actions'] += 1

            # 2. Pressing (close to opponent with ball)
            if not has_ball and team_ball_control == opponent_team:
                pressing_distance = self._calculate_pressing_distance(
                    position, players_in_frame, opponent_team
                )
                if pressing_distance is not None and pressing_distance < self.PRESSING_DISTANCE:
                    data['pressing_distance_total'] += pressing_distance
                    data['pressing_instances'] += 1

            # 3. Off-ball runs (high-speed movement without ball)
            if not has_ball and speed >= self.HIGH_SPEED_THRESHOLD:
                if not data['in_off_ball_run']:
                    # Start of off-ball run
                    data['off_ball_runs'] += 1
                    data['in_off_ball_run'] = True
                    data['off_ball_run_start'] = position

                # Track distance during run
                if data['prev_position'] is not None:
                    run_distance = np.linalg.norm(
                        np.array(position) - np.array(data['prev_position'])
                    )
                    data['off_ball_run_distance'] += run_distance
            else:
                # End of off-ball run
                data['in_off_ball_run'] = False
                data['off_ball_run_start'] = None

            # 4. Forward runs (movement towards opponent goal)
            if data['prev_position'] is not None:
                forward_run = self._is_forward_run(
                    data['prev_position'], position, team
                )
                if forward_run and speed >= 15.0:  # Running speed
                    data['forward_runs'] += 1

            # 5. Defensive recoveries (regaining possession in defensive zone)
            if has_ball and not data['prev_had_ball']:
                # Just gained possession
                if in_defensive_zone:
                    data['defensive_recoveries'] += 1

            # 6. Team cohesion (distance to nearest teammate)
            if frame_num % self.COHESION_SAMPLE_INTERVAL == 0:
                nearest_teammate_distance = self._get_nearest_teammate_distance(
                    player_id, position, team_players[team]
                )
                if nearest_teammate_distance is not None:
                    data['teammate_distances'].append(nearest_teammate_distance)

            # Update previous state
            data['prev_position'] = position
            data['prev_had_ball'] = has_ball

    def _is_in_defensive_zone(self, x, team):
        """Check if position is in defensive zone for given team"""
        if team == 1:
            # Team 1 defends left side (x=0)
            return x < self.DEFENSIVE_ZONE
        else:
            # Team 2 defends right side (x=105)
            return x > (self.field_length - self.DEFENSIVE_ZONE)

    def _calculate_pressing_distance(self, position, players_in_frame, opponent_team):
        """Calculate distance to nearest opponent with ball"""
        min_distance = None

        for player_id, player_info in players_in_frame.items():
            if player_info.get('team') == opponent_team and player_info.get('has_ball', False):
                opponent_position = player_info.get('position_transformed')
                if opponent_position is not None:
                    distance = np.linalg.norm(
                        np.array(position) - np.array(opponent_position)
                    )
                    if min_distance is None or distance < min_distance:
                        min_distance = distance

        return min_distance

    def _is_forward_run(self, prev_position, current_position, team):
        """Check if movement is towards opponent goal"""
        x_change = current_position[0] - prev_position[0]

        # Team 1 attacks right (positive x), Team 2 attacks left (negative x)
        if team == 1:
            return x_change > 1.0  # Moving at least 1m forward
        else:
            return x_change < -1.0  # Moving at least 1m forward

    def _get_nearest_teammate_distance(self, player_id, position, team_players):
        """Get distance to nearest teammate"""
        min_distance = None

        for teammate_id, teammate_info in team_players.items():
            if teammate_id == player_id:
                continue

            teammate_position = teammate_info.get('position_transformed')
            if teammate_position is not None:
                distance = np.linalg.norm(
                    np.array(position) - np.array(teammate_position)
                )
                if min_distance is None or distance < min_distance:
                    min_distance = distance

        return min_distance

    def finalize(self):
        """
        Finalize tactical statistics for all players.

        Returns:
            dict: Tactical statistics per player
        """
        stats = {}

        for player_id, data in self.player_data.items():
            # Calculate average pressing distance
            avg_pressing_distance = 0.0
            if data['pressing_instances'] > 0:
                avg_pressing_distance = data['pressing_distance_total'] / data['pressing_instances']

            # Calculate average teammate distance (cohesion)
            avg_teammate_distance = 0.0
            if data['teammate_distances']:
                avg_teammate_distance = np.mean(data['teammate_distances'])

            # Calculate pressing intensity (instances per minute)
            match_duration_minutes = self.match_data['total_frames'] / self.frame_rate / 60
            pressing_intensity = 0.0
            if match_duration_minutes > 0:
                pressing_intensity = data['pressing_instances'] / match_duration_minutes

            stats[player_id] = {
                'defensive_actions': data['defensive_actions'],
                'pressing_intensity_per_min': float(pressing_intensity),
                'avg_pressing_distance_m': float(avg_pressing_distance),
                'total_pressing_instances': data['pressing_instances'],
                'off_ball_runs': data['off_ball_runs'],
                'off_ball_run_distance_m': float(data['off_ball_run_distance']),
                'forward_runs': data['forward_runs'],
                'defensive_recoveries': data['defensive_recoveries'],
                'avg_teammate_distance_m': float(avg_teammate_distance),
                'team_cohesion_samples': len(data['teammate_distances'])
            }

        return stats

    def get_tactical_summary(self, player_id):
        """Get detailed tactical summary for a player"""
        if player_id not in self.player_data:
            return None

        data = self.player_data[player_id]

        return {
            'defensive_work_rate': {
                'actions': data['defensive_actions'],
                'recoveries': data['defensive_recoveries']
            },
            'pressing': {
                'instances': data['pressing_instances'],
                'avg_distance': (data['pressing_distance_total'] / data['pressing_instances'])
                                if data['pressing_instances'] > 0 else 0
            },
            'off_ball_movement': {
                'runs': data['off_ball_runs'],
                'distance': data['off_ball_run_distance'],
                'forward_runs': data['forward_runs']
            },
            'team_play': {
                'avg_teammate_distance': np.mean(data['teammate_distances'])
                                        if data['teammate_distances'] else 0,
                'cohesion_score': 100 - min(100, np.mean(data['teammate_distances']))
                                 if data['teammate_distances'] else 0
            }
        }
