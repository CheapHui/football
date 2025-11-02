import numpy as np
from collections import defaultdict, deque

class TemporalSmoother:
    """
    Temporal smoothing to prevent ID flickering.
    Uses voting mechanism and track continuity validation.
    """

    def __init__(self, voting_window=5, confidence_threshold=0.65):
        """
        Args:
            voting_window: Number of frames for majority voting
            confidence_threshold: Minimum confidence for ID assignment
        """
        self.voting_window = voting_window
        self.confidence_threshold = confidence_threshold

        # Track history for each ByteTrack ID
        self.track_history = defaultdict(lambda: {
            'global_id_votes': deque(maxlen=voting_window),
            'last_confirmed_id': None,
            'confidence_scores': deque(maxlen=voting_window),
            'consecutive_frames': 0
        })

        # Active tracks (currently visible)
        self.active_tracks = set()

    def smooth_id_assignment(self, track_id, proposed_global_id, confidence_score, frame_num):
        """
        Apply temporal smoothing to ID assignment.

        Args:
            track_id: ByteTrack track ID
            proposed_global_id: Proposed global ID from matching
            confidence_score: Similarity score (0-1)
            frame_num: Current frame number

        Returns:
            smoothed_global_id: Stable global ID after smoothing
            is_confident: Whether assignment is confident
        """
        history = self.track_history[track_id]

        # Add to voting history
        history['global_id_votes'].append(proposed_global_id)
        history['confidence_scores'].append(confidence_score)

        # If low confidence, use previous ID if available
        if confidence_score < self.confidence_threshold:
            if history['last_confirmed_id'] is not None:
                # Keep previous ID (low confidence change)
                return history['last_confirmed_id'], False

        # Majority voting: Find most common ID in recent frames
        if len(history['global_id_votes']) >= 3:
            vote_counts = {}
            for gid in history['global_id_votes']:
                vote_counts[gid] = vote_counts.get(gid, 0) + 1

            # Get most voted ID
            most_voted_id = max(vote_counts.items(), key=lambda x: x[1])[0]
            vote_ratio = vote_counts[most_voted_id] / len(history['global_id_votes'])

            # If strong consensus (>50% votes), use it
            # Lowered from 60% to 50% for more stability
            if vote_ratio >= 0.5:
                smoothed_id = most_voted_id
            else:
                # Weak consensus, strongly prefer keeping previous ID
                if history['last_confirmed_id'] is not None:
                    smoothed_id = history['last_confirmed_id']
                else:
                    smoothed_id = proposed_global_id
        else:
            # Not enough history
            # If we have a confirmed ID, keep it; otherwise use proposed
            if history['last_confirmed_id'] is not None and confidence_score < 0.7:
                smoothed_id = history['last_confirmed_id']
            else:
                smoothed_id = proposed_global_id

        # Update confirmed ID
        if confidence_score >= self.confidence_threshold:
            history['last_confirmed_id'] = smoothed_id
            history['consecutive_frames'] += 1
        else:
            history['consecutive_frames'] = 0

        # Mark as active
        self.active_tracks.add(track_id)

        is_confident = confidence_score >= self.confidence_threshold and history['consecutive_frames'] >= 3

        return smoothed_id, is_confident

    def validate_track_continuity(self, track_id, current_position, previous_global_id, frame_num):
        """
        Validate that track movement is continuous (not a sudden jump).

        Args:
            track_id: ByteTrack track ID
            current_position: Current player position (x, y)
            previous_global_id: Previously assigned global ID
            frame_num: Current frame number

        Returns:
            is_valid: Whether track is continuous
        """
        history = self.track_history[track_id]

        # If no previous position, accept
        if 'last_position' not in history:
            history['last_position'] = current_position
            history['last_frame'] = frame_num
            return True

        # Calculate movement
        prev_pos = history['last_position']
        prev_frame = history['last_frame']

        distance = np.linalg.norm(np.array(current_position) - np.array(prev_pos))
        frame_gap = frame_num - prev_frame

        # Max expected movement: 100 pixels per frame (running player)
        max_expected_distance = frame_gap * 100

        # If movement is too large, track might be broken
        if distance > max_expected_distance:
            # Reset voting history (track might have switched)
            history['global_id_votes'].clear()
            history['confidence_scores'].clear()
            history['consecutive_frames'] = 0
            is_valid = False
        else:
            is_valid = True

        # Update position history
        history['last_position'] = current_position
        history['last_frame'] = frame_num

        return is_valid

    def get_track_confidence(self, track_id):
        """Get confidence score for a track's ID assignment"""
        history = self.track_history[track_id]

        if len(history['confidence_scores']) == 0:
            return 0.0

        # Average recent confidence
        avg_confidence = np.mean(list(history['confidence_scores']))

        # Bonus for consecutive frames with same ID
        stability_bonus = min(0.2, history['consecutive_frames'] * 0.02)

        return min(1.0, avg_confidence + stability_bonus)

    def clear_inactive_tracks(self, active_track_ids):
        """Remove history for tracks no longer visible"""
        all_track_ids = set(self.track_history.keys())
        inactive_ids = all_track_ids - active_track_ids

        for track_id in inactive_ids:
            # Keep history for a while (they might return)
            history = self.track_history[track_id]
            if 'frames_inactive' not in history:
                history['frames_inactive'] = 0
            history['frames_inactive'] += 1

            # Remove after 30 frames of inactivity
            if history['frames_inactive'] > 30:
                del self.track_history[track_id]

        # Update active tracks
        self.active_tracks = active_track_ids

    def get_statistics(self):
        """Get smoothing statistics"""
        total_tracks = len(self.track_history)
        confident_tracks = sum(
            1 for h in self.track_history.values()
            if h['consecutive_frames'] >= 3
        )

        return {
            'total_tracks': total_tracks,
            'confident_tracks': confident_tracks,
            'confidence_rate': confident_tracks / total_tracks if total_tracks > 0 else 0
        }
