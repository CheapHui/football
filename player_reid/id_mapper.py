import numpy as np
from collections import defaultdict, deque

class IDMapper:
    """
    Maps ByteTrack temporary IDs to consistent global player IDs.
    Handles ID assignment, re-identification, and track history.
    """

    def __init__(self, similarity_threshold=0.7, history_size=30):
        """
        Args:
            similarity_threshold: Minimum similarity for re-identification (0-1)
            history_size: Number of frames to keep in history
        """
        self.similarity_threshold = similarity_threshold
        self.history_size = history_size

        # Global player database
        self.global_players = {}  # {global_id: player_info}
        self.next_global_id = 1

        # Track mapping
        self.track_to_global = {}  # {(frame_num, track_id): global_id}
        self.global_to_tracks = defaultdict(list)  # {global_id: [(frame_num, track_id), ...]}

        # Player history (for re-identification)
        self.player_history = defaultdict(lambda: {
            'features': deque(maxlen=history_size),
            'positions': deque(maxlen=history_size),
            'last_seen_frame': -1,
            'team': None,
            'team_color': None
        })

        # Active tracks (currently visible)
        self.active_global_ids = set()

        # Track confidence scores
        self.track_confidence = defaultdict(float)

    def assign_global_id(self, frame_num, track_id, features, position, team=None, team_color=None):
        """
        Assign a global ID to a track, either by matching to existing player or creating new.

        Args:
            frame_num: Current frame number
            track_id: ByteTrack track ID
            features: Appearance features
            position: Player position (x, y)
            team: Team ID (1 or 2)
            team_color: BGR team color

        Returns:
            global_id: Assigned global player ID
        """
        # Check if this track already has a global ID
        key = (frame_num, track_id)
        if key in self.track_to_global:
            global_id = self.track_to_global[key]
            self._update_player_history(global_id, frame_num, features, position, team, team_color)
            return global_id

        # Try to match with existing players
        global_id = self._match_to_existing_player(
            features, position, team, team_color, frame_num
        )

        if global_id is None:
            # Create new global player
            global_id = self._create_new_player(features, position, team, team_color)

        # Record mapping
        self.track_to_global[key] = global_id
        self.global_to_tracks[global_id].append((frame_num, track_id))

        # Update history
        self._update_player_history(global_id, frame_num, features, position, team, team_color)

        # Mark as active
        self.active_global_ids.add(global_id)

        return global_id

    def _match_to_existing_player(self, features, position, team, team_color, frame_num):
        """
        Try to match current detection to existing player.

        Returns:
            global_id if match found, None otherwise
        """
        if len(self.global_players) == 0:
            return None

        best_match_id = None
        best_score = 0.0

        for global_id, player_info in self.global_players.items():
            # Skip if player is currently active (already matched this frame)
            if global_id in self.active_global_ids:
                last_seen = self.player_history[global_id]['last_seen_frame']
                if last_seen == frame_num:
                    continue  # Already assigned this frame

            # Team filtering (if available)
            if team is not None and player_info.get('team') is not None:
                if team != player_info['team']:
                    continue  # Different team, skip

            # Calculate similarity
            similarity = self._calculate_similarity(
                features, position, global_id, frame_num
            )

            if similarity > best_score:
                best_score = similarity
                best_match_id = global_id

        # Return match if above threshold
        if best_score >= self.similarity_threshold:
            return best_match_id

        return None

    def _calculate_similarity(self, features, position, global_id, frame_num):
        """
        Calculate overall similarity between detection and existing player.

        Combines:
        - Appearance similarity (features)
        - Position proximity
        - Team consistency
        """
        history = self.player_history[global_id]

        if len(history['features']) == 0:
            return 0.0

        # 1. Appearance similarity (use recent features)
        recent_features = list(history['features'])[-5:]  # Last 5 frames
        appearance_scores = []

        for hist_feat in recent_features:
            # Cosine similarity
            score = np.dot(features, hist_feat) / (
                np.linalg.norm(features) * np.linalg.norm(hist_feat) + 1e-7
            )
            appearance_scores.append(score)

        appearance_sim = np.mean(appearance_scores) if appearance_scores else 0.0

        # 2. Position proximity (only if recently seen)
        position_sim = 0.0
        frames_since_last_seen = frame_num - history['last_seen_frame']

        if frames_since_last_seen < 30 and len(history['positions']) > 0:
            last_position = history['positions'][-1]
            distance = np.linalg.norm(np.array(position) - np.array(last_position))

            # Estimate expected movement (assume max 50 pixels per frame)
            max_expected_distance = frames_since_last_seen * 50

            if distance < max_expected_distance:
                position_sim = 1.0 - (distance / max_expected_distance)
            else:
                position_sim = 0.0
        elif frames_since_last_seen >= 30:
            # If not seen for a while, rely more on appearance
            position_sim = 0.3  # Neutral score

        # 3. Weighted combination
        # Appearance is more important for re-identification
        total_similarity = 0.7 * appearance_sim + 0.3 * position_sim

        return total_similarity

    def _create_new_player(self, features, position, team, team_color):
        """Create a new global player ID"""
        global_id = self.next_global_id
        self.next_global_id += 1

        self.global_players[global_id] = {
            'team': team,
            'team_color': team_color,
            'first_seen_frame': -1
        }

        return global_id

    def _update_player_history(self, global_id, frame_num, features, position, team, team_color):
        """Update player history with latest detection"""
        history = self.player_history[global_id]

        history['features'].append(features)
        history['positions'].append(position)
        history['last_seen_frame'] = frame_num

        # Update team if not set
        if history['team'] is None and team is not None:
            history['team'] = team
            self.global_players[global_id]['team'] = team

        if history['team_color'] is None and team_color is not None:
            history['team_color'] = team_color
            self.global_players[global_id]['team_color'] = team_color

    def clear_active_ids(self):
        """Clear active IDs (call at end of each frame)"""
        self.active_global_ids.clear()

    def get_global_id(self, frame_num, track_id):
        """Get global ID for a track"""
        key = (frame_num, track_id)
        return self.track_to_global.get(key, None)

    def get_all_mappings(self):
        """Get all track-to-global mappings"""
        return self.track_to_global

    def get_player_info(self, global_id):
        """Get player information"""
        return self.global_players.get(global_id, None)

    def remap_tracks(self, tracks):
        """
        Remap all track IDs in the tracks structure to global IDs.

        Args:
            tracks: Original tracks dict from ByteTrack

        Returns:
            remapped_tracks: Tracks with global IDs
        """
        remapped_tracks = {
            'players': [],
            'referees': tracks.get('referees', []),  # Don't remap referees (handle missing)
            'ball': tracks['ball']  # Don't remap ball
        }

        for frame_num, frame_tracks in enumerate(tracks['players']):
            remapped_frame = {}

            for track_id, track_info in frame_tracks.items():
                # Get global ID
                global_id = self.get_global_id(frame_num, track_id)

                if global_id is not None:
                    # Use global ID as key
                    remapped_frame[global_id] = track_info.copy()
                    # Store original track ID for debugging
                    remapped_frame[global_id]['original_track_id'] = track_id
                else:
                    # Keep original if not mapped (shouldn't happen)
                    remapped_frame[track_id] = track_info

            remapped_tracks['players'].append(remapped_frame)

        return remapped_tracks

    def get_statistics(self):
        """Get Re-ID statistics"""
        return {
            'total_global_players': len(self.global_players),
            'total_track_mappings': len(self.track_to_global),
            'avg_tracks_per_player': np.mean([len(tracks) for tracks in self.global_to_tracks.values()]) if self.global_to_tracks else 0
        }
