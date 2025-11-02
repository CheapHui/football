import numpy as np
from collections import defaultdict

class ShotDetector:
    """
    Detects and analyzes shots on goal.
    Tracks shot attempts, distance from goal, and shot outcomes.
    """

    def __init__(self, frame_rate=24, field_length=105.0, field_width=68.0):
        """
        Args:
            frame_rate: Video frame rate (default 24 fps)
            field_length: Field length in meters (default 105m)
            field_width: Field width in meters (default 68m)
        """
        self.frame_rate = frame_rate
        self.field_length = field_length
        self.field_width = field_width

        # Goal positions (center of goal)
        # Team 1 attacks right (goal at x=105), Team 2 attacks left (goal at x=0)
        self.goal_positions = {
            1: np.array([field_length, field_width / 2]),  # Team 1 attacks this goal
            2: np.array([0, field_width / 2])              # Team 2 attacks this goal
        }

        # Goal dimensions
        self.GOAL_WIDTH = 7.32  # meters
        self.GOAL_HEIGHT = 2.44  # meters

        # Shot detection parameters
        self.MIN_SHOT_SPEED = 15.0      # km/h - minimum speed to be considered a shot
        self.SHOT_ZONE_DISTANCE = 40.0  # meters - max distance to consider as shot
        self.MIN_GOAL_ANGLE = 10.0      # degrees - minimum angle towards goal

        # Player shot data
        self.player_data = defaultdict(lambda: {
            'shots_total': 0,
            'shots_on_target': 0,      # Would require goal detection
            'shots_off_target': 0,     # Would require goal detection
            'shots_blocked': 0,        # Would require defender detection
            'shot_distances': [],      # Distance from goal
            'shot_positions': [],      # Position where shot was taken
            'team': None,
            'prev_had_ball': False,
            'prev_position': None,
            'prev_ball_position': None
        })

        # Ball tracking for shot detection
        self.prev_ball_position = None
        self.prev_ball_speed = 0.0

    def update(self, frame_num, players_in_frame, ball_info):
        """
        Update shot detection for current frame.

        Args:
            frame_num: Current frame number
            players_in_frame: Dict of player_id -> player_info for this frame
            ball_info: Ball information dict with position and speed
        """
        if ball_info is None:
            return

        ball_position = ball_info.get('position_transformed')  # (x, y) in meters
        ball_speed = ball_info.get('speed', 0.0)  # km/h

        if ball_position is None:
            return

        # Check each player for potential shot
        for player_id, player_info in players_in_frame.items():
            has_ball = player_info.get('has_ball', False)
            player_position = player_info.get('position_transformed')
            player_team = player_info.get('team')

            if player_position is None:
                continue

            # Store team info
            if self.player_data[player_id]['team'] is None:
                self.player_data[player_id]['team'] = player_team

            data = self.player_data[player_id]

            # Detect shot: player just released ball with high speed towards goal
            if data['prev_had_ball'] and not has_ball:
                # Player just lost possession - check if it's a shot
                if self._is_shot(
                    player_id,
                    player_position,
                    ball_position,
                    ball_speed,
                    player_team
                ):
                    # Shot detected
                    self._process_shot_event(
                        player_id,
                        player_position,
                        ball_position,
                        ball_speed,
                        player_team
                    )

            # Update previous state
            data['prev_had_ball'] = has_ball
            data['prev_position'] = player_position
            data['prev_ball_position'] = ball_position

        # Update ball tracking
        self.prev_ball_position = ball_position
        self.prev_ball_speed = ball_speed

    def _is_shot(self, player_id, player_position, ball_position, ball_speed, team):
        """
        Determine if the ball release is a shot.

        Args:
            player_id: Player ID
            player_position: Player position (x, y) in meters
            ball_position: Ball position (x, y) in meters
            ball_speed: Ball speed in km/h
            team: Player's team (1 or 2)

        Returns:
            bool: True if this is a shot
        """
        if team not in [1, 2]:
            return False

        # Get target goal (team 1 attacks goal 1, team 2 attacks goal 2)
        target_goal = self.goal_positions[team]

        # Calculate distance to goal
        distance_to_goal = np.linalg.norm(
            np.array(player_position) - target_goal
        )

        # Check if in shooting zone
        if distance_to_goal > self.SHOT_ZONE_DISTANCE:
            return False

        # Check ball speed (shots are usually fast)
        if ball_speed < self.MIN_SHOT_SPEED:
            return False

        # Check if ball is moving towards goal
        ball_to_goal = target_goal - np.array(ball_position)
        ball_to_goal_normalized = ball_to_goal / (np.linalg.norm(ball_to_goal) + 1e-7)

        player_to_ball = np.array(ball_position) - np.array(player_position)
        player_to_ball_normalized = player_to_ball / (np.linalg.norm(player_to_ball) + 1e-7)

        # Calculate angle between ball direction and goal direction
        dot_product = np.dot(player_to_ball_normalized, ball_to_goal_normalized)
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
        angle_degrees = np.degrees(angle)

        # If angle is small, ball is moving towards goal
        if angle_degrees > (90 - self.MIN_GOAL_ANGLE):
            return False

        return True

    def _process_shot_event(self, player_id, player_position, ball_position, ball_speed, team):
        """
        Process a detected shot event.

        Args:
            player_id: Player who took the shot
            player_position: Player position (x, y) in meters
            ball_position: Ball position (x, y) in meters
            ball_speed: Ball speed in km/h
            team: Player's team
        """
        target_goal = self.goal_positions[team]

        # Calculate distance from goal
        distance_from_goal = np.linalg.norm(
            np.array(player_position) - target_goal
        )

        # Update statistics
        self.player_data[player_id]['shots_total'] += 1
        self.player_data[player_id]['shot_distances'].append(distance_from_goal)
        self.player_data[player_id]['shot_positions'].append(player_position)

        # Note: Determining on-target, off-target, or blocked would require:
        # - Goal detection system (to see if ball crossed goal line)
        # - Defender position analysis (to see if blocked)
        # For now, we just count total shots

    def finalize(self):
        """
        Finalize shot statistics for all players.

        Returns:
            dict: Shot statistics per player
        """
        stats = {}

        for player_id, data in self.player_data.items():
            # Calculate average shot distance
            avg_shot_distance = 0.0
            if data['shot_distances']:
                avg_shot_distance = np.mean(data['shot_distances'])

            # Calculate max/min shot distance
            max_shot_distance = max(data['shot_distances']) if data['shot_distances'] else 0.0
            min_shot_distance = min(data['shot_distances']) if data['shot_distances'] else 0.0

            stats[player_id] = {
                'shots_total': data['shots_total'],
                'shots_on_target': data['shots_on_target'],      # Future: requires goal detection
                'shots_off_target': data['shots_off_target'],    # Future: requires goal detection
                'shots_blocked': data['shots_blocked'],          # Future: requires defender analysis
                'avg_shot_distance_m': avg_shot_distance,
                'max_shot_distance_m': max_shot_distance,
                'min_shot_distance_m': min_shot_distance,
                'shot_count': len(data['shot_distances'])
            }

        return stats

    def get_shot_details(self, player_id):
        """Get detailed shot information for a player"""
        if player_id not in self.player_data:
            return None

        data = self.player_data[player_id]

        shot_list = []
        for i, (distance, position) in enumerate(zip(data['shot_distances'], data['shot_positions'])):
            shot_list.append({
                'shot_number': i + 1,
                'distance_from_goal_m': distance,
                'position': position,
                'x': position[0],
                'y': position[1]
            })

        return {
            'total_shots': data['shots_total'],
            'average_distance': np.mean(data['shot_distances']) if data['shot_distances'] else 0,
            'shots': shot_list
        }

    def get_shot_map_data(self, player_id=None, team=None):
        """
        Get shot map data for visualization.

        Args:
            player_id: Optional player ID to filter
            team: Optional team to filter

        Returns:
            list: List of shot positions with metadata
        """
        shot_map = []

        for pid, data in self.player_data.items():
            # Apply filters
            if player_id is not None and pid != player_id:
                continue
            if team is not None and data['team'] != team:
                continue

            for position, distance in zip(data['shot_positions'], data['shot_distances']):
                shot_map.append({
                    'player_id': pid,
                    'team': data['team'],
                    'position': position,
                    'distance_from_goal': distance
                })

        return shot_map
