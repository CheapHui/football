import numpy as np
from .appearance_extractor import AppearanceExtractor
from .id_mapper import IDMapper
from .temporal_smoother import TemporalSmoother

class PlayerReID:
    """
    Main player re-identification system.
    Combines appearance features and position tracking for consistent player IDs.
    Enhanced with temporal smoothing for stability.
    """

    def __init__(self, similarity_threshold=0.65, use_team_filtering=True, use_temporal_smoothing=True):
        """
        Args:
            similarity_threshold: Threshold for re-identification (0-1)
            use_team_filtering: Whether to use team colors for filtering
            use_temporal_smoothing: Enable temporal smoothing to prevent ID flickering
        """
        self.appearance_extractor = AppearanceExtractor()
        self.id_mapper = IDMapper(similarity_threshold=similarity_threshold)
        self.use_team_filtering = use_team_filtering
        self.use_temporal_smoothing = use_temporal_smoothing

        # Temporal smoother for ID stability
        # Increased voting window for more stable IDs
        if use_temporal_smoothing:
            self.temporal_smoother = TemporalSmoother(
                voting_window=60,           # MODERATE: 60 frames = 2.5 sec at 24fps
                confidence_threshold=0.30   # MODERATE: Very lenient matching
            )
        else:
            self.temporal_smoother = None

    def process_tracks(self, video_frames, tracks):
        """
        Process all tracks and assign global IDs.

        Args:
            video_frames: List of video frames
            tracks: Tracks dict from ByteTrack {players, referees, ball}

        Returns:
            remapped_tracks: Tracks with consistent global player IDs
        """
        print("Starting player re-identification...")

        total_frames = len(tracks['players'])

        for frame_num in range(total_frames):
            if frame_num % 100 == 0:
                print(f"Re-ID processing frame {frame_num}/{total_frames}")

            frame = video_frames[frame_num]
            frame_players = tracks['players'][frame_num]

            # Process each player in this frame
            for track_id, track_info in frame_players.items():
                bbox = track_info['bbox']
                position = track_info.get('position', self._get_center(bbox))
                team = track_info.get('team', None)
                team_color = track_info.get('team_color', None)

                # Extract appearance features
                if self.use_team_filtering and team_color is not None:
                    features = self.appearance_extractor.extract_team_filtered_features(
                        frame, bbox, team_color
                    )
                else:
                    features = self.appearance_extractor.extract_features(
                        frame, bbox, team_color
                    )

                # Assign global ID (initial assignment from similarity matching)
                initial_global_id = self.id_mapper.assign_global_id(
                    frame_num, track_id, features, position, team, team_color
                )

                # Apply temporal smoothing if enabled
                if self.use_temporal_smoothing and self.temporal_smoother is not None:
                    # Get similarity score for confidence
                    similarity_score = self._get_match_confidence(
                        features, initial_global_id
                    )

                    # Validate track continuity
                    is_continuous = self.temporal_smoother.validate_track_continuity(
                        track_id, position, initial_global_id, frame_num
                    )

                    # Apply temporal smoothing
                    smoothed_global_id, is_confident = self.temporal_smoother.smooth_id_assignment(
                        track_id, initial_global_id, similarity_score, frame_num
                    )

                    global_id = smoothed_global_id
                    track_info['reid_confidence'] = similarity_score
                    track_info['reid_is_continuous'] = is_continuous
                else:
                    global_id = initial_global_id

                # Store global ID in track info
                track_info['global_id'] = global_id

            # Clear active IDs after processing frame
            self.id_mapper.clear_active_ids()

            # Clear inactive tracks in temporal smoother
            if self.use_temporal_smoothing and self.temporal_smoother is not None:
                active_track_ids = set(frame_players.keys())
                self.temporal_smoother.clear_inactive_tracks(active_track_ids)

        # Remap all tracks to use global IDs
        remapped_tracks = self.id_mapper.remap_tracks(tracks)

        # Print statistics
        stats = self.id_mapper.get_statistics()
        print(f"\nRe-ID Statistics:")
        print(f"  Total unique players identified: {stats['total_global_players']}")
        print(f"  Total track assignments: {stats['total_track_mappings']}")
        print(f"  Average tracks per player: {stats['avg_tracks_per_player']:.2f}")

        if self.use_temporal_smoothing and self.temporal_smoother is not None:
            smooth_stats = self.temporal_smoother.get_statistics()
            print(f"\nTemporal Smoothing Statistics:")
            print(f"  Total tracks processed: {smooth_stats['total_tracks']}")
            print(f"  Confident tracks: {smooth_stats['confident_tracks']}")
            print(f"  Confidence rate: {smooth_stats['confidence_rate']:.1%}")

        return remapped_tracks

    def _get_match_confidence(self, features, global_id):
        """Get confidence score for a global ID match"""
        if global_id not in self.id_mapper.player_history:
            return 0.5  # Neutral confidence for new players

        history = self.id_mapper.player_history[global_id]
        if len(history['features']) == 0:
            return 0.5

        # Calculate similarity with recent features
        recent_features = list(history['features'])[-3:]  # Last 3 frames
        similarities = []

        for hist_feat in recent_features:
            sim = self.appearance_extractor.compute_similarity(features, hist_feat)
            similarities.append(sim)

        return np.mean(similarities) if similarities else 0.5

    def get_player_info(self, global_id):
        """Get information about a specific player"""
        return self.id_mapper.get_player_info(global_id)

    def get_all_players(self):
        """Get all identified players"""
        return self.id_mapper.global_players

    def _get_center(self, bbox):
        """Calculate bounding box center"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def export_reid_mapping(self, output_path):
        """
        Export Re-ID mapping to JSON for analysis.

        Args:
            output_path: Path to save JSON file
        """
        import json

        mapping_data = {
            'global_players': {},
            'track_mappings': {}
        }

        # Export global players
        for global_id, player_info in self.id_mapper.global_players.items():
            mapping_data['global_players'][str(global_id)] = {
                'team': int(player_info['team']) if player_info['team'] is not None else None,
                'team_color': player_info['team_color'].tolist() if player_info.get('team_color') is not None else None
            }

        # Export track mappings
        for (frame_num, track_id), global_id in self.id_mapper.track_to_global.items():
            key = f"frame_{frame_num}_track_{track_id}"
            mapping_data['track_mappings'][key] = int(global_id)

        # Save to file
        with open(output_path, 'w') as f:
            json.dump(mapping_data, f, indent=2)

        print(f"Re-ID mapping exported to {output_path}")
