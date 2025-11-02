"""
Position-based ID tracker for additional stability.
Uses spatial continuity to prevent ID switches.
"""

import numpy as np
from collections import defaultdict, deque


class PositionTracker:
    """
    Track player positions over time to enforce spatial continuity.
    Prevents ID switches when players are far apart.
    """

    def __init__(self, max_distance_per_frame=150, history_length=60):
        """
        Args:
            max_distance_per_frame: Maximum pixels a player can move per frame
            history_length: Number of frames to keep in history
        """
        self.max_distance_per_frame = max_distance_per_frame
        self.history_length = history_length

        # Position history for each global ID
        self.position_history = defaultdict(lambda: deque(maxlen=history_length))
        self.last_seen_frame = {}  # {global_id: frame_num}

    def update_position(self, global_id, position, frame_num):
        """
        Update position history for a player.

        Args:
            global_id: Global player ID
            position: (x, y) position
            frame_num: Current frame number
        """
        self.position_history[global_id].append(position)
        self.last_seen_frame[global_id] = frame_num

    def is_position_valid(self, global_id, proposed_position, frame_num):
        """
        Check if a proposed position is valid for a player.

        Args:
            global_id: Global player ID
            proposed_position: (x, y) proposed new position
            frame_num: Current frame number

        Returns:
            bool: True if position is valid (continuous)
        """
        if global_id not in self.position_history or len(self.position_history[global_id]) == 0:
            # New player, accept any position
            return True

        # Get last known position
        last_position = self.position_history[global_id][-1]
        last_frame = self.last_seen_frame.get(global_id, frame_num - 1)

        # Calculate expected max distance
        frame_gap = frame_num - last_frame
        max_distance = self.max_distance_per_frame * max(1, frame_gap)

        # Calculate actual distance
        distance = np.linalg.norm(np.array(proposed_position) - np.array(last_position))

        return distance <= max_distance

    def get_predicted_position(self, global_id):
        """
        Predict next position based on recent movement.

        Args:
            global_id: Global player ID

        Returns:
            (x, y) predicted position or None
        """
        if global_id not in self.position_history or len(self.position_history[global_id]) < 2:
            return None

        positions = list(self.position_history[global_id])

        # Simple linear prediction based on last 2 positions
        last_pos = np.array(positions[-1])
        prev_pos = np.array(positions[-2])
        velocity = last_pos - prev_pos

        predicted = last_pos + velocity
        return tuple(predicted)

    def find_closest_match(self, position, candidate_ids, frame_num, exclude_ids=None):
        """
        Find the closest matching player ID based on position.

        Args:
            position: (x, y) position to match
            candidate_ids: List of possible global IDs
            frame_num: Current frame number
            exclude_ids: Set of IDs to exclude

        Returns:
            best_id: Best matching ID or None
            distance: Distance to best match
        """
        if exclude_ids is None:
            exclude_ids = set()

        best_id = None
        best_distance = float('inf')

        position = np.array(position)

        for global_id in candidate_ids:
            if global_id in exclude_ids:
                continue

            # Get predicted position
            predicted = self.get_predicted_position(global_id)

            if predicted is not None:
                distance = np.linalg.norm(position - np.array(predicted))
            elif global_id in self.position_history and len(self.position_history[global_id]) > 0:
                # Use last known position
                last_pos = np.array(self.position_history[global_id][-1])
                last_frame = self.last_seen_frame.get(global_id, frame_num - 1)
                frame_gap = frame_num - last_frame

                distance = np.linalg.norm(position - last_pos)

                # Penalize old positions
                age_penalty = frame_gap * 10
                distance += age_penalty
            else:
                continue

            if distance < best_distance:
                best_distance = distance
                best_id = global_id

        return best_id, best_distance

    def prune_old_tracks(self, frame_num, max_age=120):
        """
        Remove tracks that haven't been seen recently.

        Args:
            frame_num: Current frame number
            max_age: Maximum frames since last seen
        """
        ids_to_remove = []

        for global_id, last_frame in self.last_seen_frame.items():
            if frame_num - last_frame > max_age:
                ids_to_remove.append(global_id)

        for global_id in ids_to_remove:
            if global_id in self.position_history:
                del self.position_history[global_id]
            if global_id in self.last_seen_frame:
                del self.last_seen_frame[global_id]

    def get_statistics(self):
        """Get tracking statistics"""
        return {
            'tracked_players': len(self.position_history),
            'avg_history_length': np.mean([len(h) for h in self.position_history.values()]) if self.position_history else 0
        }
