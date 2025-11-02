import cv2
import numpy as np
from itertools import combinations

class HomographyEstimator:
    def __init__(self):
        # Standard football pitch dimensions (meters)
        self.pitch_length = 105
        self.pitch_width = 68

        # Define known field features in real-world coordinates (meters)
        # Using half-pitch for better accuracy
        self.field_features = {
            # Penalty box corners (right side)
            'penalty_box_tr': (52.5, 13.85),  # Top right
            'penalty_box_br': (52.5, 54.15),  # Bottom right
            'penalty_box_tl': (52.5 - 16.5, 13.85),  # Top left
            'penalty_box_bl': (52.5 - 16.5, 54.15),  # Bottom left

            # Goal area corners (right side)
            'goal_area_tr': (52.5, 24.85),
            'goal_area_br': (52.5, 43.15),
            'goal_area_tl': (52.5 - 5.5, 24.85),
            'goal_area_bl': (52.5 - 5.5, 43.15),

            # Center circle and line
            'center_top': (52.5, 34 - 9.15),
            'center_bottom': (52.5, 34 + 9.15),
            'center_left': (52.5 - 9.15, 34),
            'center_right': (52.5 + 9.15, 34),

            # Halfway line corners
            'halfway_top': (52.5, 0),
            'halfway_bottom': (52.5, 68),
        }

    def match_keypoints_to_field(self, detected_keypoints, frame_shape):
        """
        Match detected keypoints to known field features.
        This is a simplified version - in practice, you'd use more sophisticated matching.
        """
        if len(detected_keypoints) < 4:
            return None

        # Sort keypoints by position for basic matching
        keypoints_sorted = sorted(detected_keypoints, key=lambda p: (p[1], p[0]))

        # For now, return None and let user select points manually
        # In a full implementation, this would use feature matching
        return None

    def estimate_homography_from_manual_points(self, pixel_points, field_points):
        """
        Estimate homography matrix from manually selected corresponding points.
        pixel_points: List of (x, y) in image
        field_points: List of (x, y) in meters
        """
        if len(pixel_points) != len(field_points) or len(pixel_points) < 4:
            raise ValueError("Need at least 4 corresponding points")

        pixel_points = np.array(pixel_points, dtype=np.float32)
        field_points = np.array(field_points, dtype=np.float32)

        # Calculate homography matrix
        H, mask = cv2.findHomography(pixel_points, field_points, cv2.RANSAC, 5.0)

        return H

    def estimate_homography_from_penalty_box(self, frame):
        """
        Semi-automatic: Detect penalty box and estimate homography.
        This provides a good starting point.
        """
        from .field_line_detector import FieldLineDetector

        detector = FieldLineDetector()
        result = detector.detect_field_keypoints(frame)

        keypoints = result['keypoints']

        if len(keypoints) >= 4:
            # Try to identify penalty box corners
            # This is a simplified approach
            pixel_points = keypoints[:4]  # Take first 4 points

            # Assume these are penalty box corners (this needs refinement)
            field_points = [
                (52.5 - 16.5, 13.85),  # Top left
                (52.5, 13.85),         # Top right
                (52.5 - 16.5, 54.15),  # Bottom left
                (52.5, 54.15),         # Bottom right
            ]

            return self.estimate_homography_from_manual_points(pixel_points, field_points)

        return None

    def get_default_homography_points(self):
        """
        Return default points for manual selection.
        User should click these points on the video frame.
        """
        return {
            'pixel_points_instructions': [
                "Click penalty box top-left corner",
                "Click penalty box top-right corner",
                "Click penalty box bottom-left corner",
                "Click penalty box bottom-right corner"
            ],
            'field_points': [
                (52.5 - 16.5, 13.85),  # Penalty box top-left
                (52.5, 13.85),          # Penalty box top-right
                (52.5 - 16.5, 54.15),  # Penalty box bottom-left
                (52.5, 54.15),          # Penalty box bottom-right
            ]
        }

    def create_simple_homography(self, frame_shape):
        """
        Create a simple homography for testing/demo purposes.
        Assumes penalty box is visible in center-right of frame.
        """
        height, width = frame_shape[:2]

        # Estimate penalty box location (right side of frame)
        # These are rough estimates - will need adjustment per video
        pixel_points = [
            (width * 0.5, height * 0.3),   # Top left
            (width * 0.85, height * 0.25), # Top right
            (width * 0.48, height * 0.75), # Bottom left
            (width * 0.88, height * 0.8),  # Bottom right
        ]

        field_points = [
            (52.5 - 16.5, 13.85),  # Penalty box top-left
            (52.5, 13.85),          # Penalty box top-right
            (52.5 - 16.5, 54.15),  # Penalty box bottom-left
            (52.5, 54.15),          # Penalty box bottom-right
        ]

        return self.estimate_homography_from_manual_points(pixel_points, field_points)

    def transform_point(self, point, H):
        """Transform a point from pixel to field coordinates using homography H"""
        if H is None:
            return None

        point = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, H)
        return transformed[0][0].tolist()

    def validate_homography(self, H, test_points_pixel, test_points_field):
        """Validate homography by checking reprojection error"""
        if H is None:
            return False, float('inf')

        errors = []
        for pixel_pt, field_pt in zip(test_points_pixel, test_points_field):
            transformed = self.transform_point(pixel_pt, H)
            if transformed is not None:
                error = np.sqrt((transformed[0] - field_pt[0])**2 +
                              (transformed[1] - field_pt[1])**2)
                errors.append(error)

        mean_error = np.mean(errors) if errors else float('inf')
        is_valid = mean_error < 2.0  # Less than 2 meters error

        return is_valid, mean_error
