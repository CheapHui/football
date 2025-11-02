import numpy as np
from collections import defaultdict

class BallInteractionAnalyzer:
    """
    Analyzes player ball interaction patterns.
    Tracks touches, possession time, dribbling, etc.
    """

    def __init__(self, frame_rate=24):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
        """
        self.frame_rate = frame_rate

        # Player ball interaction data
        self.player_data = defaultdict(lambda: {
            'touches': 0,                    # Number of ball touches
            'possession_frames': 0,          # Total frames with ball
            'possession_segments': [],       # List of (start_frame, end_frame)
            'dribble_distance': 0.0,         # Distance covered while having ball
            'current_possession_start': None,
            'prev_had_ball': False,
            'prev_frame': None
        })

        # Match-level data
        self.match_data = {
            'total_frames': 0,
            'total_possession_frames': 0,    # Total frames where any player has ball
            'ball_in_play_frames': 0         # Frames where ball is tracked
        }

    def update(self, player_id, player_info, has_ball, frame_num):
        """
        Update ball interaction statistics for a player.

        Args:
            player_id: Player ID
            player_info: Player track info for current frame
            has_ball: Boolean indicating if player has ball
            frame_num: Current frame number
        """
        data = self.player_data[player_id]

        # Detect ball touch (transition from not having ball to having ball)
        if has_ball and not data['prev_had_ball']:
            data['touches'] += 1
            data['current_possession_start'] = frame_num

        # Track possession time
        if has_ball:
            data['possession_frames'] += 1
            self.match_data['total_possession_frames'] += 1

            # Calculate dribble distance (distance covered while having ball)
            if data['prev_frame'] is not None:
                frame_gap = frame_num - data['prev_frame']
                if frame_gap > 0:
                    speed = player_info.get('speed', 0.0)  # km/h
                    # Distance = speed * time
                    segment_distance = (speed / 3.6) * (frame_gap / self.frame_rate)  # Convert to m/s
                    data['dribble_distance'] += segment_distance

        # End of possession segment
        if not has_ball and data['prev_had_ball']:
            if data['current_possession_start'] is not None:
                data['possession_segments'].append((
                    data['current_possession_start'],
                    data['prev_frame']
                ))
                data['current_possession_start'] = None

        # Update previous state
        data['prev_had_ball'] = has_ball
        data['prev_frame'] = frame_num

    def update_match_stats(self, frame_num, ball_tracked):
        """
        Update match-level statistics.

        Args:
            frame_num: Current frame number
            ball_tracked: Boolean indicating if ball is tracked in this frame
        """
        self.match_data['total_frames'] = max(self.match_data['total_frames'], frame_num + 1)
        if ball_tracked:
            self.match_data['ball_in_play_frames'] += 1

    def finalize(self):
        """
        Finalize ball interaction statistics for all players.

        Returns:
            dict: Ball interaction statistics per player
        """
        stats = {}

        # Calculate match duration
        match_duration_sec = self.match_data['total_frames'] / self.frame_rate

        for player_id, data in self.player_data.items():
            # Close any open possession segment
            if data['current_possession_start'] is not None and data['prev_frame'] is not None:
                data['possession_segments'].append((
                    data['current_possession_start'],
                    data['prev_frame']
                ))

            # Calculate possession time in seconds
            possession_time_sec = data['possession_frames'] / self.frame_rate

            # Calculate possession percentage (relative to match duration)
            possession_percentage = 0.0
            if match_duration_sec > 0:
                possession_percentage = (possession_time_sec / match_duration_sec) * 100

            # Calculate average possession duration
            avg_possession_duration_sec = 0.0
            if data['touches'] > 0:
                avg_possession_duration_sec = possession_time_sec / data['touches']

            # Store statistics
            stats[player_id] = {
                'touches': data['touches'],
                'possession_time_sec': possession_time_sec,
                'possession_percentage': possession_percentage,
                'dribble_distance_m': data['dribble_distance'],
                'avg_possession_duration_sec': avg_possession_duration_sec
            }

        return stats

    def get_possession_details(self, player_id):
        """Get detailed possession segments for a player"""
        if player_id not in self.player_data:
            return []

        possession_details = []
        for start_frame, end_frame in self.player_data[player_id]['possession_segments']:
            duration_sec = (end_frame - start_frame + 1) / self.frame_rate

            possession_details.append({
                'start_frame': start_frame,
                'end_frame': end_frame,
                'duration_sec': duration_sec
            })

        return possession_details

    def get_match_stats(self):
        """Get match-level ball statistics"""
        total_sec = self.match_data['total_frames'] / self.frame_rate
        ball_in_play_sec = self.match_data['ball_in_play_frames'] / self.frame_rate
        possession_sec = self.match_data['total_possession_frames'] / self.frame_rate

        return {
            'total_duration_sec': total_sec,
            'ball_in_play_sec': ball_in_play_sec,
            'ball_in_play_percentage': (ball_in_play_sec / total_sec * 100) if total_sec > 0 else 0,
            'total_possession_sec': possession_sec,
            'possession_percentage': (possession_sec / total_sec * 100) if total_sec > 0 else 0
        }
