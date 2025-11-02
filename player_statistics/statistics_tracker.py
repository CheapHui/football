import numpy as np
from collections import defaultdict
from .movement_analyzer import MovementAnalyzer
from .ball_interaction_analyzer import BallInteractionAnalyzer
from .pass_detector import PassDetector
from .shot_detector import ShotDetector
from .positional_analyzer import PositionalAnalyzer
from .tactical_analyzer import TacticalAnalyzer

class PlayerStatistics:
    """
    Main statistics tracker for player performance analysis.
    Tracks movement, ball interaction, and positional data.
    """

    def __init__(self, frame_rate=24):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
        """
        self.frame_rate = frame_rate

        # Initialize analyzers
        self.movement_analyzer = MovementAnalyzer(frame_rate=frame_rate)
        self.ball_interaction_analyzer = BallInteractionAnalyzer(frame_rate=frame_rate)
        self.pass_detector = PassDetector(frame_rate=frame_rate)
        self.shot_detector = ShotDetector(frame_rate=frame_rate)
        self.positional_analyzer = PositionalAnalyzer()
        self.tactical_analyzer = TacticalAnalyzer(frame_rate=frame_rate)

        # Player statistics storage
        self.player_stats = defaultdict(lambda: self._init_player_stats())

        # Match info
        self.match_info = {
            'total_frames': 0,
            'duration_seconds': 0,
            'teams': {1: [], 2: []}
        }

    def _init_player_stats(self):
        """Initialize statistics structure for a player"""
        return {
            'player_id': None,
            'team': None,
            'team_color': None,

            # Movement statistics
            'movement': {
                'total_distance_m': 0.0,
                'avg_speed_kmh': 0.0,
                'top_speed_kmh': 0.0,
                'sprint_count': 0,
                'sprint_distance_m': 0.0,
                'acceleration_count': 0,
                'deceleration_count': 0,
                'time_distribution': {
                    'walking': 0.0,      # % of time
                    'jogging': 0.0,
                    'running': 0.0,
                    'sprinting': 0.0
                }
            },

            # Ball interaction statistics
            'ball_interaction': {
                'touches': 0,
                'possession_time_sec': 0.0,
                'possession_percentage': 0.0,
                'dribble_distance_m': 0.0,
                'avg_possession_duration_sec': 0.0
            },

            # Passing statistics
            'passing': {
                'passes_attempted': 0,
                'passes_completed': 0,
                'passes_intercepted': 0,
                'pass_accuracy_pct': 0.0,
                'avg_pass_distance_m': 0.0,
                'pass_distance_breakdown': {
                    'short_passes': 0,
                    'medium_passes': 0,
                    'long_passes': 0
                },
                'pass_direction_breakdown': {
                    'forward_passes': 0,
                    'backward_passes': 0,
                    'lateral_passes': 0
                }
            },

            # Shot statistics
            'shots': {
                'shots_total': 0,
                'shots_on_target': 0,
                'shots_off_target': 0,
                'shots_blocked': 0,
                'avg_shot_distance_m': 0.0,
                'max_shot_distance_m': 0.0,
                'min_shot_distance_m': 0.0,
                'shot_count': 0
            },

            # Positional statistics (basic - for backwards compatibility)
            'positioning': {
                'avg_position': None,           # (x, y) in meters
                'position_variance': 0.0,
                'positions_history': [],         # List of (x, y) positions
                'defensive_third_time_pct': 0.0,
                'middle_third_time_pct': 0.0,
                'attacking_third_time_pct': 0.0
            },

            # Advanced positional statistics (Phase 3)
            'positional_advanced': {
                'avg_position': {'x': 0.0, 'y': 0.0},
                'position_variance': 0.0,
                'heat_map': [],
                'heat_map_shape': {'rows': 0, 'cols': 0},
                'zone_distribution': {
                    'defensive_third_pct': 0.0,
                    'middle_third_pct': 0.0,
                    'attacking_third_pct': 0.0
                },
                'distance_metrics': {
                    'avg_distance_from_own_goal_m': 0.0,
                    'avg_distance_from_opponent_goal_m': 0.0
                },
                'field_coverage_pct': 0.0,
                'total_positions_tracked': 0
            },

            # Tactical statistics (Phase 3)
            'tactical': {
                'defensive_actions': 0,
                'pressing_intensity_per_min': 0.0,
                'avg_pressing_distance_m': 0.0,
                'total_pressing_instances': 0,
                'off_ball_runs': 0,
                'off_ball_run_distance_m': 0.0,
                'forward_runs': 0,
                'defensive_recoveries': 0,
                'avg_teammate_distance_m': 0.0,
                'team_cohesion_samples': 0
            },

            # Frame tracking
            'frames_tracked': 0,
            'first_frame': None,
            'last_frame': None
        }

    def update_frame(self, frame_num, tracks, team_ball_control):
        """
        Update statistics for current frame.

        Args:
            frame_num: Current frame number
            tracks: Tracks dict with players, referees, ball
            team_ball_control: Array of team possession per frame
        """
        if frame_num == 0:
            self.match_info['total_frames'] = len(tracks['players'])
            self.match_info['duration_seconds'] = len(tracks['players']) / self.frame_rate

        # Get ball information for this frame
        ball_info = None
        if frame_num < len(tracks['ball']) and 1 in tracks['ball'][frame_num]:
            ball_data = tracks['ball'][frame_num][1]
            ball_info = {
                'position_transformed': ball_data.get('position_transformed'),
                'speed': ball_data.get('speed', 0.0)
            }

        # Update for each player in this frame
        for player_id, player_info in tracks['players'][frame_num].items():
            # Initialize if first time seeing this player
            if self.player_stats[player_id]['player_id'] is None:
                self.player_stats[player_id]['player_id'] = player_id
                self.player_stats[player_id]['team'] = player_info.get('team')
                self.player_stats[player_id]['team_color'] = player_info.get('team_color')
                self.player_stats[player_id]['first_frame'] = frame_num

                # Add to team roster (only for valid teams 1 or 2)
                team = player_info.get('team')
                if team in [1, 2] and player_id not in self.match_info['teams'].get(team, []):
                    self.match_info['teams'][team].append(player_id)

            # Update last seen frame
            self.player_stats[player_id]['last_frame'] = frame_num
            self.player_stats[player_id]['frames_tracked'] += 1

            # Update movement statistics
            self.movement_analyzer.update(player_id, player_info, frame_num)

            # Update ball interaction statistics
            has_ball = player_info.get('has_ball', False)
            self.ball_interaction_analyzer.update(player_id, player_info, has_ball, frame_num)

            # Update positional data
            self._update_positional_stats(player_id, player_info)

        # Update pass detection (frame-level, analyzes all players)
        ball_position = ball_info['position_transformed'] if ball_info else None
        self.pass_detector.update(frame_num, tracks['players'][frame_num], ball_position)

        # Update shot detection (frame-level, analyzes all players)
        self.shot_detector.update(frame_num, tracks['players'][frame_num], ball_info)

        # Update positional analysis (Phase 3)
        for player_id, player_info in tracks['players'][frame_num].items():
            self.positional_analyzer.update(player_id, player_info, frame_num)

        # Update tactical analysis (Phase 3)
        current_team_control = team_ball_control[frame_num] if frame_num < len(team_ball_control) else -1
        self.tactical_analyzer.update(frame_num, tracks['players'][frame_num], current_team_control)

    def _update_positional_stats(self, player_id, player_info):
        """Update positional statistics for a player"""
        pos_transformed = player_info.get('position_transformed')

        if pos_transformed is not None:
            x, y = pos_transformed

            # Store position history
            self.player_stats[player_id]['positioning']['positions_history'].append((x, y))

            # Update field zone time (thirds of the pitch)
            # Assuming 105m pitch: 0-35m (defensive), 35-70m (middle), 70-105m (attacking)
            if x < 35:
                zone = 'defensive_third_time_pct'
            elif x < 70:
                zone = 'middle_third_time_pct'
            else:
                zone = 'attacking_third_time_pct'

            # Increment frame count for this zone
            current_frames = self.player_stats[player_id]['frames_tracked']
            if current_frames > 0:
                # Recalculate percentage
                for z in ['defensive_third_time_pct', 'middle_third_time_pct', 'attacking_third_time_pct']:
                    if z == zone:
                        self.player_stats[player_id]['positioning'][z] = \
                            ((self.player_stats[player_id]['positioning'][z] * (current_frames - 1)) + 100) / current_frames
                    else:
                        self.player_stats[player_id]['positioning'][z] = \
                            (self.player_stats[player_id]['positioning'][z] * (current_frames - 1)) / current_frames

    def finalize_statistics(self):
        """
        Finalize all statistics after processing all frames.
        Calculate averages, aggregations, etc.
        """
        # Finalize movement statistics
        movement_stats = self.movement_analyzer.finalize()

        # Finalize ball interaction statistics
        ball_stats = self.ball_interaction_analyzer.finalize()

        # Finalize pass statistics
        pass_stats = self.pass_detector.finalize()

        # Finalize shot statistics
        shot_stats = self.shot_detector.finalize()

        # Finalize positional statistics (Phase 3)
        positional_stats = self.positional_analyzer.finalize()

        # Finalize tactical statistics (Phase 3)
        tactical_stats = self.tactical_analyzer.finalize()

        # Merge into player stats
        for player_id in self.player_stats.keys():
            if player_id in movement_stats:
                self.player_stats[player_id]['movement'] = movement_stats[player_id]

            if player_id in ball_stats:
                self.player_stats[player_id]['ball_interaction'] = ball_stats[player_id]

            if player_id in pass_stats:
                self.player_stats[player_id]['passing'] = pass_stats[player_id]

            if player_id in shot_stats:
                self.player_stats[player_id]['shots'] = shot_stats[player_id]

            if player_id in positional_stats:
                self.player_stats[player_id]['positional_advanced'] = positional_stats[player_id]

            if player_id in tactical_stats:
                self.player_stats[player_id]['tactical'] = tactical_stats[player_id]

            # Calculate basic positional averages (backwards compatibility)
            self._finalize_positional_stats(player_id)

    def _finalize_positional_stats(self, player_id):
        """Finalize positional statistics for a player"""
        positions = self.player_stats[player_id]['positioning']['positions_history']

        if positions:
            # Calculate average position
            avg_x = np.mean([p[0] for p in positions])
            avg_y = np.mean([p[1] for p in positions])
            self.player_stats[player_id]['positioning']['avg_position'] = (avg_x, avg_y)

            # Calculate position variance (how much player roams)
            variance_x = np.var([p[0] for p in positions])
            variance_y = np.var([p[1] for p in positions])
            self.player_stats[player_id]['positioning']['position_variance'] = \
                np.sqrt(variance_x + variance_y)

        # Clear position history to save memory (keep only summary stats)
        # Uncomment if memory is an issue:
        # self.player_stats[player_id]['positioning']['positions_history'] = []

    def get_player_stats(self, player_id):
        """Get statistics for a specific player"""
        return self.player_stats.get(player_id, None)

    def get_team_stats(self, team_id):
        """Get aggregated statistics for a team"""
        team_players = self.match_info['teams'].get(team_id, [])

        if not team_players:
            return None

        team_stats = {
            'team_id': team_id,
            'player_count': len(team_players),
            'total_distance_m': 0.0,
            'avg_distance_per_player_m': 0.0,
            'total_sprints': 0,
            'total_ball_touches': 0,
            'avg_touches_per_player': 0.0
        }

        for player_id in team_players:
            if player_id in self.player_stats:
                stats = self.player_stats[player_id]
                team_stats['total_distance_m'] += stats['movement']['total_distance_m']
                team_stats['total_sprints'] += stats['movement']['sprint_count']
                team_stats['total_ball_touches'] += stats['ball_interaction']['touches']

        if len(team_players) > 0:
            team_stats['avg_distance_per_player_m'] = team_stats['total_distance_m'] / len(team_players)
            team_stats['avg_touches_per_player'] = team_stats['total_ball_touches'] / len(team_players)

        return team_stats

    def get_all_stats(self):
        """Get all statistics (match, players, teams)"""
        return {
            'match_info': self.match_info,
            'players': dict(self.player_stats),
            'teams': {
                1: self.get_team_stats(1),
                2: self.get_team_stats(2)
            }
        }
