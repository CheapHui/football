"""
Advanced Tactical Analysis Module

Provides functionality for:
- Formation detection (4-4-2, 4-3-3, etc.)
- Formation change tracking
- Team shape analysis (compact/stretched)
- Pressing trigger detection
- Counter-attack pattern analysis
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, Counter
import json


class AdvancedTacticalAnalyzer:
    """
    Analyzes advanced tactical patterns and team formations.
    """

    def __init__(self, field_length=105.0, field_width=68.0):
        """
        Args:
            field_length: Field length in meters (default 105m)
            field_width: Field width in meters (default 68m)
        """
        self.field_length = field_length
        self.field_width = field_width

        # Formation templates (relative positions in defensive shape)
        # Format: [defenders, midfielders, forwards] with y-positions
        self.formation_templates = {
            '4-4-2': {
                'lines': [4, 4, 2],
                'defensive_x': [15, 35, 60],  # Approximate x positions when defending
                'description': '4 defenders, 4 midfielders, 2 forwards'
            },
            '4-3-3': {
                'lines': [4, 3, 3],
                'defensive_x': [15, 40, 70],
                'description': '4 defenders, 3 midfielders, 3 forwards'
            },
            '4-2-3-1': {
                'lines': [4, 2, 3, 1],
                'defensive_x': [15, 35, 55, 75],
                'description': '4 defenders, 2 defensive midfielders, 3 attacking midfielders, 1 forward'
            },
            '3-5-2': {
                'lines': [3, 5, 2],
                'defensive_x': [15, 40, 70],
                'description': '3 defenders, 5 midfielders, 2 forwards'
            },
            '5-3-2': {
                'lines': [5, 3, 2],
                'defensive_x': [15, 45, 75],
                'description': '5 defenders, 3 midfielders, 2 forwards'
            },
            '4-5-1': {
                'lines': [4, 5, 1],
                'defensive_x': [15, 40, 75],
                'description': '4 defenders, 5 midfielders, 1 forward (defensive)'
            }
        }

        # Tactical pattern storage
        self.team_formations = {1: [], 2: []}  # Formation history per team
        self.pressing_events = {1: [], 2: []}  # Pressing trigger events
        self.counter_attacks = {1: [], 2: []}  # Counter-attack sequences
        self.team_shape_history = {1: [], 2: []}  # Team compactness over time

    def detect_formation(self, player_positions, team, frame_num, ball_possession_team=None):
        """
        Detect team formation based on player positions.

        Args:
            player_positions: List of (x, y) positions for team players
            team: Team number (1 or 2)
            frame_num: Current frame number
            ball_possession_team: Which team has the ball (for context)

        Returns:
            dict: Formation info including detected formation and confidence
        """
        if len(player_positions) < 8:
            return None  # Need minimum players to detect formation

        positions = np.array(player_positions)

        # Sort by x-position (defensive to attacking)
        sorted_indices = np.argsort(positions[:, 0])
        sorted_positions = positions[sorted_indices]

        # Cluster players into lines based on x-position
        lines = self._cluster_into_lines(sorted_positions[:, 0])

        # Match against formation templates
        best_match = None
        best_score = 0

        for formation_name, template in self.formation_templates.items():
            score = self._match_formation(lines, template['lines'])
            if score > best_score:
                best_score = score
                best_match = formation_name

        formation_info = {
            'frame': frame_num,
            'formation': best_match,
            'confidence': best_score,
            'num_players': len(player_positions),
            'lines': lines,
            'description': self.formation_templates[best_match]['description'] if best_match else 'Unknown'
        }

        self.team_formations[team].append(formation_info)

        return formation_info

    def _cluster_into_lines(self, x_positions, max_gap=15.0):
        """
        Cluster player x-positions into defensive lines.

        Args:
            x_positions: Array of x-positions (sorted)
            max_gap: Maximum gap to consider same line (meters)

        Returns:
            list: Number of players in each line
        """
        if len(x_positions) == 0:
            return []

        lines = []
        current_line = 1

        for i in range(1, len(x_positions)):
            gap = x_positions[i] - x_positions[i-1]
            if gap > max_gap:
                lines.append(current_line)
                current_line = 1
            else:
                current_line += 1

        lines.append(current_line)  # Add last line

        return lines

    def _match_formation(self, detected_lines, template_lines):
        """
        Calculate similarity between detected lines and formation template.

        Args:
            detected_lines: Detected player distribution
            template_lines: Formation template distribution

        Returns:
            float: Similarity score (0-1)
        """
        if len(detected_lines) != len(template_lines):
            # Penalize different number of lines
            penalty = 0.2 * abs(len(detected_lines) - len(template_lines))
            score = max(0, 1.0 - penalty)
        else:
            score = 1.0

        # Compare line counts
        min_len = min(len(detected_lines), len(template_lines))
        for i in range(min_len):
            diff = abs(detected_lines[i] - template_lines[i])
            score -= 0.1 * diff  # Penalty for each player difference

        return max(0, score)

    def track_formation_changes(self, team, window_size=300):
        """
        Detect when a team changes formation.

        Args:
            team: Team number
            window_size: Number of frames to analyze

        Returns:
            list: Formation change events
        """
        if len(self.team_formations[team]) < window_size:
            return []

        formation_changes = []
        recent_formations = self.team_formations[team][-window_size:]

        # Group by time windows
        window_frames = 100  # Analyze every 100 frames
        for i in range(0, len(recent_formations), window_frames):
            window = recent_formations[i:i+window_frames]
            if not window:
                continue

            # Find most common formation in this window
            formations = [f['formation'] for f in window if f['formation']]
            if not formations:
                continue

            most_common = Counter(formations).most_common(1)[0][0]

            if formation_changes:
                prev_formation = formation_changes[-1]['formation']
                if most_common != prev_formation:
                    formation_changes.append({
                        'frame': window[0]['frame'],
                        'formation': most_common,
                        'previous_formation': prev_formation
                    })
            else:
                formation_changes.append({
                    'frame': window[0]['frame'],
                    'formation': most_common,
                    'previous_formation': None
                })

        return formation_changes

    def analyze_team_shape(self, player_positions, team, frame_num):
        """
        Analyze team shape (compactness, width, depth).

        Args:
            player_positions: List of (x, y) positions for team players
            team: Team number
            frame_num: Current frame number

        Returns:
            dict: Shape metrics
        """
        if len(player_positions) < 2:
            return None

        positions = np.array(player_positions)

        # Calculate dimensions
        x_range = np.max(positions[:, 0]) - np.min(positions[:, 0])  # Depth
        y_range = np.max(positions[:, 1]) - np.min(positions[:, 1])  # Width

        # Calculate compactness (average distance from centroid)
        centroid = np.mean(positions, axis=0)
        distances = np.linalg.norm(positions - centroid, axis=1)
        avg_distance = np.mean(distances)

        # Classify shape
        if x_range < 25 and y_range < 30:
            shape_type = 'very_compact'
        elif x_range < 35 and y_range < 40:
            shape_type = 'compact'
        elif x_range > 50 or y_range > 50:
            shape_type = 'stretched'
        else:
            shape_type = 'balanced'

        shape_info = {
            'frame': frame_num,
            'depth_m': float(x_range),
            'width_m': float(y_range),
            'compactness': float(avg_distance),
            'shape_type': shape_type,
            'centroid': centroid.tolist()
        }

        self.team_shape_history[team].append(shape_info)

        return shape_info

    def detect_pressing_trigger(self, frame_num, ball_position, defending_team_positions,
                                attacking_team_positions, team, previous_ball_position=None):
        """
        Detect pressing triggers (coordinated defensive pressure).

        Args:
            frame_num: Current frame number
            ball_position: (x, y) ball position
            defending_team_positions: Positions of defending team players
            attacking_team_positions: Positions of attacking team players
            team: Defending team number
            previous_ball_position: Ball position in previous frame

        Returns:
            dict or None: Pressing event info
        """
        if len(defending_team_positions) < 3:
            return None

        ball_pos = np.array(ball_position)
        defending_pos = np.array(defending_team_positions)

        # Calculate distances from ball to defenders
        distances = np.linalg.norm(defending_pos - ball_pos, axis=1)

        # Pressing criteria:
        # 1. At least 2 players within 10m of ball
        # 2. Team centroid moving toward ball (if previous position available)
        # 3. High defensive intensity

        close_players = np.sum(distances < 10.0)

        if close_players >= 2:
            # Calculate team movement toward ball
            centroid = np.mean(defending_pos, axis=0)
            distance_to_ball = np.linalg.norm(centroid - ball_pos)

            pressing_intensity = close_players / max(1, distance_to_ball / 10.0)

            if pressing_intensity > 0.5:  # Threshold for pressing
                pressing_event = {
                    'frame': frame_num,
                    'team': team,
                    'ball_position': ball_position,
                    'close_players': int(close_players),
                    'pressing_intensity': float(pressing_intensity),
                    'distance_to_ball': float(distance_to_ball)
                }

                self.pressing_events[team].append(pressing_event)
                return pressing_event

        return None

    def detect_counter_attack(self, frame_num, team, ball_possession_changed,
                            current_positions, previous_positions,
                            ball_position, previous_ball_position):
        """
        Detect counter-attack patterns.

        A counter-attack is characterized by:
        1. Regaining possession
        2. Rapid forward movement
        3. Ball moving toward opponent's goal quickly

        Args:
            frame_num: Current frame number
            team: Attacking team number
            ball_possession_changed: Whether possession just changed
            current_positions: Current team positions
            previous_positions: Positions from previous frames
            ball_position: Current ball position
            previous_ball_position: Previous ball position

        Returns:
            dict or None: Counter-attack event info
        """
        if not ball_possession_changed or len(current_positions) < 3:
            return None

        current_pos = np.array(current_positions)
        ball_pos = np.array(ball_position)
        prev_ball_pos = np.array(previous_ball_position) if previous_ball_position else ball_pos

        # Calculate ball movement speed
        ball_movement = np.linalg.norm(ball_pos - prev_ball_pos)

        # Check if ball is moving forward rapidly
        forward_direction = ball_pos[0] > prev_ball_pos[0]  # Assuming attack direction is +x
        rapid_movement = ball_movement > 5.0  # More than 5m per frame

        if forward_direction and rapid_movement:
            # Calculate team sprint
            avg_x = np.mean(current_pos[:, 0])
            forward_players = np.sum(current_pos[:, 0] > avg_x)

            counter_event = {
                'frame': frame_num,
                'team': team,
                'ball_speed': float(ball_movement),
                'forward_players': int(forward_players),
                'start_position': prev_ball_pos.tolist(),
                'current_position': ball_pos.tolist()
            }

            self.counter_attacks[team].append(counter_event)
            return counter_event

        return None

    def get_tactical_summary(self, team):
        """
        Get comprehensive tactical summary for a team.

        Args:
            team: Team number

        Returns:
            dict: Tactical summary
        """
        formations = self.team_formations[team]
        pressing_events = self.pressing_events[team]
        counter_attacks = self.counter_attacks[team]
        shape_history = self.team_shape_history[team]

        # Most common formation
        if formations:
            formation_names = [f['formation'] for f in formations if f and f['formation']]
            most_common_formation = Counter(formation_names).most_common(1)[0] if formation_names else (None, 0)
        else:
            most_common_formation = (None, 0)

        # Average shape metrics
        if shape_history:
            avg_depth = np.mean([s['depth_m'] for s in shape_history])
            avg_width = np.mean([s['width_m'] for s in shape_history])
            avg_compactness = np.mean([s['compactness'] for s in shape_history])
            shape_types = [s['shape_type'] for s in shape_history]
            most_common_shape = Counter(shape_types).most_common(1)[0][0] if shape_types else 'unknown'
        else:
            avg_depth = 0
            avg_width = 0
            avg_compactness = 0
            most_common_shape = 'unknown'

        return {
            'team': team,
            'formations': {
                'most_common': most_common_formation[0] if most_common_formation else None,
                'frequency': most_common_formation[1] if most_common_formation else 0,
                'total_detections': len(formations),
                'formation_changes': len(self.track_formation_changes(team))
            },
            'team_shape': {
                'avg_depth_m': float(avg_depth),
                'avg_width_m': float(avg_width),
                'avg_compactness_m': float(avg_compactness),
                'most_common_shape': most_common_shape
            },
            'pressing': {
                'total_pressing_events': len(pressing_events),
                'avg_pressing_intensity': float(np.mean([p['pressing_intensity'] for p in pressing_events])) if pressing_events else 0
            },
            'counter_attacks': {
                'total_counter_attacks': len(counter_attacks),
                'avg_counter_speed': float(np.mean([c['ball_speed'] for c in counter_attacks])) if counter_attacks else 0
            }
        }

    def export_tactical_analysis(self, output_path='output_stats/tactical_analysis.json'):
        """
        Export tactical analysis to JSON.

        Args:
            output_path: Path to save analysis

        Returns:
            str: Path to saved file
        """
        import os

        analysis = {
            'team_1': self.get_tactical_summary(1),
            'team_2': self.get_tactical_summary(2),
            'formation_templates': self.formation_templates
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(analysis, f, indent=2)

        print(f"Exported tactical analysis to {output_path}")
        return output_path
