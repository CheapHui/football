import numpy as np
from collections import defaultdict

class PassDetector:
    """
    Detects and analyzes passes between players.
    Tracks pass attempts, completions, accuracy, and pass types.
    """

    def __init__(self, frame_rate=24):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
        """
        self.frame_rate = frame_rate

        # Pass distance thresholds (meters)
        self.SHORT_PASS = 15.0      # < 15m
        self.MEDIUM_PASS = 30.0     # 15-30m
        # Long pass: > 30m

        # Pass detection parameters
        self.MIN_POSSESSION_FRAMES = 5  # Minimum frames to count as possession
        self.MAX_PASS_TIME = 3.0        # Maximum time for ball to travel (seconds)

        # Player pass data
        self.player_data = defaultdict(lambda: {
            'passes_attempted': 0,
            'passes_completed': 0,
            'passes_intercepted': 0,
            'short_passes': 0,      # < 15m
            'medium_passes': 0,     # 15-30m
            'long_passes': 0,       # > 30m
            'forward_passes': 0,    # Towards opponent goal
            'backward_passes': 0,   # Away from opponent goal
            'lateral_passes': 0,    # Sideways
            'pass_distances': [],   # List of pass distances
            'last_possession_frame': None,
            'last_position': None,
            'team': None
        })

        # Track current ball possession
        self.current_possessor = None
        self.possession_start_frame = None
        self.possession_start_position = None

    def update(self, frame_num, players_in_frame, ball_position):
        """
        Update pass detection for current frame.

        Args:
            frame_num: Current frame number
            players_in_frame: Dict of player_id -> player_info for this frame
            ball_position: Ball position (x, y) in field coordinates, or None
        """
        # Find who has the ball in this frame
        current_ball_holder = None
        ball_holder_position = None
        ball_holder_team = None

        for player_id, player_info in players_in_frame.items():
            if player_info.get('has_ball', False):
                current_ball_holder = player_id
                ball_holder_position = player_info.get('position_transformed')
                ball_holder_team = player_info.get('team')

                # Store team info if not already stored
                if self.player_data[player_id]['team'] is None:
                    self.player_data[player_id]['team'] = ball_holder_team
                break

        # Detect possession change (potential pass)
        if current_ball_holder is not None and self.current_possessor is not None:
            if current_ball_holder != self.current_possessor:
                # Possession changed - a pass occurred
                self._process_pass_event(
                    frame_num,
                    self.current_possessor,
                    current_ball_holder,
                    self.possession_start_position,
                    ball_holder_position,
                    self.possession_start_frame,
                    players_in_frame
                )

        # Update current possession
        if current_ball_holder is not None:
            # Check if possession is stable (held for minimum frames)
            if current_ball_holder == self.current_possessor:
                # Same player still has ball
                pass
            else:
                # New possessor
                self.current_possessor = current_ball_holder
                self.possession_start_frame = frame_num
                self.possession_start_position = ball_holder_position
        else:
            # No one has ball (ball in flight or out of play)
            pass

    def _process_pass_event(self, frame_num, passer_id, receiver_id,
                           pass_start_pos, pass_end_pos, pass_start_frame,
                           players_in_frame):
        """
        Process a detected pass event.

        Args:
            frame_num: Current frame number
            passer_id: Player who passed the ball
            receiver_id: Player who received the ball
            pass_start_pos: Starting position (x, y) in meters
            pass_end_pos: Ending position (x, y) in meters
            pass_start_frame: Frame when pass started
            players_in_frame: Dict of all players in current frame
        """
        if pass_start_pos is None or pass_end_pos is None:
            return

        # Calculate pass distance
        pass_distance = np.linalg.norm(
            np.array(pass_end_pos) - np.array(pass_start_pos)
        )

        # Calculate pass time
        pass_time = (frame_num - pass_start_frame) / self.frame_rate

        # Ignore if pass time is too long (not a direct pass)
        if pass_time > self.MAX_PASS_TIME:
            return

        # Get team information
        passer_team = self.player_data[passer_id]['team']
        receiver_team = players_in_frame.get(receiver_id, {}).get('team')

        # Determine if pass was completed or intercepted
        pass_completed = (passer_team == receiver_team)

        # Update passer statistics
        self.player_data[passer_id]['passes_attempted'] += 1
        self.player_data[passer_id]['pass_distances'].append(pass_distance)

        if pass_completed:
            self.player_data[passer_id]['passes_completed'] += 1
        else:
            self.player_data[passer_id]['passes_intercepted'] += 1

        # Classify pass by distance
        if pass_distance < self.SHORT_PASS:
            self.player_data[passer_id]['short_passes'] += 1
        elif pass_distance < self.MEDIUM_PASS:
            self.player_data[passer_id]['medium_passes'] += 1
        else:
            self.player_data[passer_id]['long_passes'] += 1

        # Classify pass by direction
        # Assuming field is 105m, attacking right means x increases
        x_change = pass_end_pos[0] - pass_start_pos[0]
        y_change = abs(pass_end_pos[1] - pass_start_pos[1])

        # Determine attacking direction based on team
        # Team 1 attacks right (x increases), Team 2 attacks left (x decreases)
        if passer_team == 1:
            attacking_forward = x_change > 0
        elif passer_team == 2:
            attacking_forward = x_change < 0
        else:
            # Unknown team, assume forward is positive x
            attacking_forward = x_change > 0

        # Classify direction
        if abs(x_change) > y_change:
            # Predominantly horizontal pass
            if attacking_forward:
                self.player_data[passer_id]['forward_passes'] += 1
            else:
                self.player_data[passer_id]['backward_passes'] += 1
        else:
            # Predominantly lateral pass
            self.player_data[passer_id]['lateral_passes'] += 1

    def finalize(self):
        """
        Finalize pass statistics for all players.

        Returns:
            dict: Pass statistics per player
        """
        stats = {}

        for player_id, data in self.player_data.items():
            # Calculate pass accuracy
            pass_accuracy = 0.0
            if data['passes_attempted'] > 0:
                pass_accuracy = (data['passes_completed'] / data['passes_attempted']) * 100

            # Calculate average pass distance
            avg_pass_distance = 0.0
            if data['pass_distances']:
                avg_pass_distance = np.mean(data['pass_distances'])

            stats[player_id] = {
                'passes_attempted': data['passes_attempted'],
                'passes_completed': data['passes_completed'],
                'passes_intercepted': data['passes_intercepted'],
                'pass_accuracy_pct': pass_accuracy,
                'avg_pass_distance_m': avg_pass_distance,
                'pass_distance_breakdown': {
                    'short_passes': data['short_passes'],      # < 15m
                    'medium_passes': data['medium_passes'],    # 15-30m
                    'long_passes': data['long_passes']         # > 30m
                },
                'pass_direction_breakdown': {
                    'forward_passes': data['forward_passes'],
                    'backward_passes': data['backward_passes'],
                    'lateral_passes': data['lateral_passes']
                }
            }

        return stats

    def get_pass_details(self, player_id):
        """Get detailed pass information for a player"""
        if player_id not in self.player_data:
            return None

        data = self.player_data[player_id]

        return {
            'total_attempts': data['passes_attempted'],
            'completed': data['passes_completed'],
            'intercepted': data['passes_intercepted'],
            'accuracy': (data['passes_completed'] / data['passes_attempted'] * 100) if data['passes_attempted'] > 0 else 0,
            'distance_stats': {
                'average': np.mean(data['pass_distances']) if data['pass_distances'] else 0,
                'max': max(data['pass_distances']) if data['pass_distances'] else 0,
                'min': min(data['pass_distances']) if data['pass_distances'] else 0
            },
            'breakdown': {
                'short': data['short_passes'],
                'medium': data['medium_passes'],
                'long': data['long_passes'],
                'forward': data['forward_passes'],
                'backward': data['backward_passes'],
                'lateral': data['lateral_passes']
            }
        }
