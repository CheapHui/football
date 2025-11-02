import numpy as np
import cv2

class ViewTransformer():
    def __init__(self, use_field_detection=True, adaptive_zoom=True, use_player_height_fallback=True):
        self.use_field_detection = use_field_detection
        self.adaptive_zoom = adaptive_zoom
        self.use_player_height_fallback = use_player_height_fallback
        self.persepctive_trasnformer = None
        self.adaptive_homography = None
        self.frame_homographies = {}
        self.player_height_calibrator = None

        # Fallback: old hardcoded values (for backward compatibility)
        if not use_field_detection:
            court_width = 68
            court_length = 23.32

            self.pixel_vertices = np.array([[110, 1035],
                                   [265, 275],
                                   [910, 260],
                                   [1640, 915]])

            self.target_vertices = np.array([
                [0,court_width],
                [0, 0],
                [court_length, 0],
                [court_length, court_width]
            ])

            self.pixel_vertices = self.pixel_vertices.astype(np.float32)
            self.target_vertices = self.target_vertices.astype(np.float32)

            self.persepctive_trasnformer = cv2.getPerspectiveTransform(self.pixel_vertices, self.target_vertices)

    def estimate_homography_from_frame(self, frame):
        """Estimate homography using field detection or manual calibration"""
        from field_detector import HomographyEstimator

        estimator = HomographyEstimator()

        # Try automatic detection first (currently creates simple estimate)
        H = estimator.create_simple_homography(frame.shape)

        if H is not None:
            self.persepctive_trasnformer = H
            return True

        return False

    def set_homography_matrix(self, H):
        """Manually set homography matrix"""
        self.persepctive_trasnformer = H

    def setup_adaptive_homography(self, H_reference, video_frames):
        """Setup adaptive homography for videos with zoom"""
        if not self.adaptive_zoom:
            return

        from field_detector.adaptive_homography import AdaptiveHomography

        self.adaptive_homography = AdaptiveHomography()
        self.adaptive_homography.set_reference_calibration(H_reference)

        # Calculate adaptive homographies for all frames
        self.adaptive_homography.calculate_adaptive_homographies(video_frames, sample_rate=10)

        # Store frame homographies
        self.frame_homographies = self.adaptive_homography.frame_homographies

        print(f"Adaptive homography initialized with {len(self.frame_homographies)} frames")

    def transform_point(self, point, frame_num=None):
        """
        Transform point from pixel to field coordinates.
        Uses frame-specific homography if adaptive zoom is enabled.
        """
        # Get appropriate homography for this frame
        if self.adaptive_zoom and frame_num is not None and frame_num in self.frame_homographies:
            H = self.frame_homographies[frame_num]
        else:
            H = self.persepctive_trasnformer

        if H is None:
            return None

        reshaped_point = point.reshape(-1,1,2).astype(np.float32)
        tranform_point = cv2.perspectiveTransform(reshaped_point, H)
        return tranform_point.reshape(-1,2)

    def setup_player_height_calibration(self, tracks, avg_height=1.8, interval=10):
        """
        Setup player height-based calibration as fallback when field features not visible.

        Args:
            tracks: All object tracks
            avg_height: Average player height in meters (default 1.75m)
            interval: Calibration interval in frames (default 10)
        """
        if not self.use_player_height_fallback:
            return

        from player_height_calibrator import PlayerHeightCalibrator

        self.player_height_calibrator = PlayerHeightCalibrator(
            avg_player_height_meters=avg_height,
            calibration_interval=interval
        )

        # Pre-calculate all scale factors
        self.player_height_calibrator.add_player_height_calibration_to_tracks(tracks)

    def add_transformed_position_to_tracks(self,tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info['position_adjusted']
                    position = np.array(position)
                    # Pass frame_num for adaptive homography
                    position_trasnformed = self.transform_point(position, frame_num=frame_num)
                    if position_trasnformed is not None:
                        position_trasnformed = position_trasnformed.squeeze().tolist()
                    tracks[object][frame_num][track_id]['position_transformed'] = position_trasnformed

                    # Store scale factor for player-height-based distance calculation
                    if self.player_height_calibrator:
                        scale = self.player_height_calibrator.get_scale_for_frame(
                            tracks['players'], frame_num
                        )
                        tracks[object][frame_num][track_id]['scale_factor'] = scale