import numpy as np
from collections import defaultdict

class MovementAnalyzer:
    """
    Analyzes player movement patterns and physical metrics.
    Tracks distance, speed, sprints, accelerations, etc.
    """

    def __init__(self, frame_rate=24):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
        """
        self.frame_rate = frame_rate

        # Speed thresholds (km/h)
        self.WALKING_SPEED = 7.0       # < 7 km/h
        self.JOGGING_SPEED = 15.0      # 7-15 km/h
        self.RUNNING_SPEED = 20.0      # 15-20 km/h
        self.SPRINTING_SPEED = 24.0    # > 24 km/h

        # Acceleration threshold (km/h per second)
        self.ACCELERATION_THRESHOLD = 3.0

        # Player movement data
        self.player_data = defaultdict(lambda: {
            'speeds': [],              # List of speeds per frame
            'distances': [],           # List of distances per frame segment
            'sprint_segments': [],     # List of (start_frame, end_frame, distance)
            'accelerations': [],
            'decelerations': [],
            'time_in_zones': {
                'walking': 0,
                'jogging': 0,
                'running': 0,
                'sprinting': 0
            },
            'prev_speed': 0.0,
            'prev_frame': None
        })

    def update(self, player_id, player_info, frame_num):
        """
        Update movement statistics for a player.

        Args:
            player_id: Player ID
            player_info: Player track info for current frame
            frame_num: Current frame number
        """
        # Get speed and distance (already calculated by speed_and_distance_estimator)
        speed = player_info.get('speed', 0.0)       # km/h
        distance = player_info.get('distance', 0.0)  # Total distance in meters

        data = self.player_data[player_id]

        # Store speed
        data['speeds'].append(speed)

        # Calculate distance for this frame segment
        if data['prev_frame'] is not None:
            frame_gap = frame_num - data['prev_frame']
            if frame_gap > 0:
                # Distance = speed * time
                segment_distance = (speed / 3.6) * (frame_gap / self.frame_rate)  # Convert km/h to m/s
                data['distances'].append(segment_distance)
            else:
                data['distances'].append(0.0)
        else:
            data['distances'].append(0.0)

        # Classify speed zone
        if speed < self.WALKING_SPEED:
            data['time_in_zones']['walking'] += 1
        elif speed < self.JOGGING_SPEED:
            data['time_in_zones']['jogging'] += 1
        elif speed < self.RUNNING_SPEED:
            data['time_in_zones']['running'] += 1
        else:
            data['time_in_zones']['sprinting'] += 1

        # Detect sprints (speed > 24 km/h)
        if speed >= self.SPRINTING_SPEED:
            # Check if continuing a sprint
            if data['sprint_segments'] and data['sprint_segments'][-1][1] == data['prev_frame']:
                # Extend current sprint
                start, end, sprint_dist = data['sprint_segments'][-1]
                data['sprint_segments'][-1] = (start, frame_num, sprint_dist + data['distances'][-1])
            else:
                # Start new sprint
                data['sprint_segments'].append((frame_num, frame_num, data['distances'][-1]))

        # Detect accelerations and decelerations
        if data['prev_speed'] > 0 and data['prev_frame'] is not None:
            frame_gap = frame_num - data['prev_frame']
            if frame_gap > 0:
                time_gap = frame_gap / self.frame_rate  # seconds
                speed_change = speed - data['prev_speed']
                acceleration = speed_change / time_gap  # km/h per second

                if acceleration > self.ACCELERATION_THRESHOLD:
                    data['accelerations'].append({
                        'frame': frame_num,
                        'acceleration': acceleration
                    })
                elif acceleration < -self.ACCELERATION_THRESHOLD:
                    data['decelerations'].append({
                        'frame': frame_num,
                        'deceleration': abs(acceleration)
                    })

        # Update previous values
        data['prev_speed'] = speed
        data['prev_frame'] = frame_num

    def finalize(self):
        """
        Finalize movement statistics for all players.

        Returns:
            dict: Movement statistics per player
        """
        stats = {}

        for player_id, data in self.player_data.items():
            if not data['speeds']:
                continue

            total_frames = len(data['speeds'])

            # Calculate statistics
            stats[player_id] = {
                'total_distance_m': sum(data['distances']),
                'avg_speed_kmh': np.mean(data['speeds']),
                'top_speed_kmh': max(data['speeds']),
                'sprint_count': len(data['sprint_segments']),
                'sprint_distance_m': sum([s[2] for s in data['sprint_segments']]),
                'acceleration_count': len(data['accelerations']),
                'deceleration_count': len(data['decelerations']),
                'time_distribution': {
                    'walking': (data['time_in_zones']['walking'] / total_frames) * 100,
                    'jogging': (data['time_in_zones']['jogging'] / total_frames) * 100,
                    'running': (data['time_in_zones']['running'] / total_frames) * 100,
                    'sprinting': (data['time_in_zones']['sprinting'] / total_frames) * 100
                }
            }

        return stats

    def get_sprint_details(self, player_id):
        """Get detailed sprint information for a player"""
        if player_id not in self.player_data:
            return []

        sprint_details = []
        for start_frame, end_frame, distance in self.player_data[player_id]['sprint_segments']:
            duration_sec = (end_frame - start_frame + 1) / self.frame_rate
            avg_sprint_speed = (distance / duration_sec) * 3.6  # m/s to km/h

            sprint_details.append({
                'start_frame': start_frame,
                'end_frame': end_frame,
                'duration_sec': duration_sec,
                'distance_m': distance,
                'avg_speed_kmh': avg_sprint_speed
            })

        return sprint_details
