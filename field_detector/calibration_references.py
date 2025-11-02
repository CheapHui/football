"""
Multiple calibration reference options for different camera angles.
Supports: Penalty Box, Center Circle, Goal Area, Halfway Line, etc.
"""

import numpy as np

class CalibrationReferences:
    """
    Provides multiple calibration reference options based on visible field features.
    Standard FIFA football pitch dimensions.
    """

    def __init__(self):
        # Standard pitch dimensions (meters)
        self.pitch_length = 105
        self.pitch_width = 68

        # All reference options with their real-world coordinates
        self.references = {
            'penalty_box': {
                'name': 'Penalty Box (16.5m x 40.3m)',
                'description': 'Best for side camera angles',
                'points': [
                    (52.5 - 16.5, 13.85),  # Top-left
                    (52.5, 13.85),          # Top-right (goal line)
                    (52.5 - 16.5, 54.15),  # Bottom-left
                    (52.5, 54.15),          # Bottom-right (goal line)
                ],
                'instructions': [
                    "Click penalty box TOP-LEFT corner",
                    "Click penalty box TOP-RIGHT corner (near goal)",
                    "Click penalty box BOTTOM-LEFT corner",
                    "Click penalty box BOTTOM-RIGHT corner (near goal)"
                ],
                'min_visibility': 0.7  # Need 70% visible
            },

            'center_circle': {
                'name': 'Center Circle (9.15m radius)',
                'description': 'Best for wide camera angles, always visible',
                'points': [
                    (52.5, 34 - 9.15),      # Top of circle
                    (52.5 + 9.15, 34),      # Right of circle
                    (52.5, 34 + 9.15),      # Bottom of circle
                    (52.5 - 9.15, 34),      # Left of circle
                ],
                'instructions': [
                    "Click center circle TOP point",
                    "Click center circle RIGHT point",
                    "Click center circle BOTTOM point",
                    "Click center circle LEFT point"
                ],
                'min_visibility': 0.8  # Need 80% visible (usually fully visible)
            },

            'center_circle_and_halfway': {
                'name': 'Center Circle + Halfway Line',
                'description': 'Uses center circle and halfway line touchpoints',
                'points': [
                    (52.5, 34 - 9.15),      # Center circle top
                    (52.5, 34 + 9.15),      # Center circle bottom
                    (52.5, 0),              # Halfway line top edge
                    (52.5, 68),             # Halfway line bottom edge
                ],
                'instructions': [
                    "Click center circle TOP point",
                    "Click center circle BOTTOM point",
                    "Click halfway line TOP edge (touchline)",
                    "Click halfway line BOTTOM edge (touchline)"
                ],
                'min_visibility': 0.75
            },

            'goal_area': {
                'name': 'Goal Area (5.5m x 18.3m)',
                'description': 'Best for close-up goal angles',
                'points': [
                    (52.5 - 5.5, 24.85),    # Top-left
                    (52.5, 24.85),          # Top-right (goal line)
                    (52.5 - 5.5, 43.15),    # Bottom-left
                    (52.5, 43.15),          # Bottom-right (goal line)
                ],
                'instructions': [
                    "Click goal area (6-yard box) TOP-LEFT corner",
                    "Click goal area TOP-RIGHT corner (on goal line)",
                    "Click goal area BOTTOM-LEFT corner",
                    "Click goal area BOTTOM-RIGHT corner (on goal line)"
                ],
                'min_visibility': 0.6
            },

            'penalty_spot_and_circle': {
                'name': 'Penalty Spot + Arc',
                'description': 'Uses penalty spot and arc points',
                'points': [
                    (52.5 - 11, 34),        # Penalty spot
                    (52.5 - 16.5, 34 - 9.15),  # Arc left
                    (52.5 - 16.5, 34 + 9.15),  # Arc right
                    (52.5, 34),             # Goal line center
                ],
                'instructions': [
                    "Click penalty spot",
                    "Click penalty arc LEFT endpoint",
                    "Click penalty arc RIGHT endpoint",
                    "Click goal line at CENTER"
                ],
                'min_visibility': 0.65
            },

            'corner_to_penalty': {
                'name': 'Corner to Penalty Box',
                'description': 'Uses corner flag and penalty box',
                'points': [
                    (0, 0),                 # Corner flag
                    (16.5, 13.85),          # Penalty box near corner
                    (0, 68),                # Opposite corner flag
                    (16.5, 54.15),          # Penalty box far corner
                ],
                'instructions': [
                    "Click CORNER FLAG (top corner)",
                    "Click penalty box corner (near first corner flag)",
                    "Click opposite CORNER FLAG (bottom corner)",
                    "Click penalty box corner (near second corner flag)"
                ],
                'min_visibility': 0.6
            }
        }

    def get_reference_by_name(self, name):
        """Get reference configuration by name"""
        return self.references.get(name)

    def get_all_references(self):
        """Get all available references"""
        return self.references

    def get_recommended_reference(self, frame):
        """
        Analyze frame and recommend best calibration reference.
        Returns recommended reference name.
        """
        # This is a simplified version - in practice, would detect visible features

        # For now, return center_circle as most universally visible
        return 'center_circle'

    def detect_visible_references(self, frame):
        """
        Detect which calibration references are visible in frame.
        Returns list of visible reference names.
        """
        from .field_line_detector import FieldLineDetector

        detector = FieldLineDetector()
        result = detector.detect_field_keypoints(frame)

        visible = []

        # Simple heuristic: if we detect enough keypoints, certain features likely visible
        num_keypoints = len(result['keypoints'])

        if num_keypoints > 8:
            visible.append('penalty_box')
        if num_keypoints > 4:
            visible.append('center_circle')
        if num_keypoints > 6:
            visible.append('center_circle_and_halfway')
        if num_keypoints > 3:
            visible.append('goal_area')

        # If nothing detected, at least suggest center circle (usually visible)
        if not visible:
            visible.append('center_circle')

        return visible

    def validate_reference_points(self, pixel_points, reference_name):
        """
        Validate that clicked points are reasonable for the reference.
        Checks point ordering, distances, etc.
        """
        if len(pixel_points) != 4:
            return False, "Need exactly 4 points"

        reference = self.get_reference_by_name(reference_name)
        if not reference:
            return False, "Invalid reference name"

        # Check that points are not too close
        points_array = np.array(pixel_points)
        for i in range(len(points_array)):
            for j in range(i+1, len(points_array)):
                dist = np.linalg.norm(points_array[i] - points_array[j])
                if dist < 20:  # Minimum 20 pixels apart
                    return False, f"Points {i+1} and {j+1} are too close"

        # Check aspect ratio for certain references
        if reference_name == 'penalty_box':
            # Penalty box should have approximate 16.5:40.3 ratio (≈ 0.41)
            x_coords = points_array[:, 0]
            y_coords = points_array[:, 1]
            width = np.max(x_coords) - np.min(x_coords)
            height = np.max(y_coords) - np.min(y_coords)

            if width > 0 and height > 0:
                ratio = min(width, height) / max(width, height)
                expected_ratio = 16.5 / 40.3  # ≈ 0.41

                if ratio < 0.2 or ratio > 0.7:
                    return False, "Penalty box aspect ratio seems wrong. Check your points!"

        elif reference_name == 'center_circle':
            # Center circle points should form roughly circular shape
            center = points_array.mean(axis=0)
            distances = [np.linalg.norm(pt - center) for pt in points_array]
            avg_dist = np.mean(distances)
            max_deviation = max([abs(d - avg_dist) / avg_dist for d in distances])

            if max_deviation > 0.3:  # 30% deviation
                return False, "Center circle points don't form a circle. Check your points!"

        return True, "Points validated successfully"

    def get_field_dimensions_for_reference(self, reference_name):
        """Get the actual field dimensions for a reference"""
        reference = self.get_reference_by_name(reference_name)
        if not reference:
            return None

        return reference['points']

    def visualize_reference_overlay(self, frame, reference_name):
        """
        Draw an overlay showing where to click for the reference.
        Helpful guide for users.
        """
        import cv2

        overlay = frame.copy()
        reference = self.get_reference_by_name(reference_name)

        if not reference:
            return frame

        # Draw instructions on frame
        y_offset = 30
        for i, instruction in enumerate(reference['instructions'], 1):
            color = (0, 255, 0) if i == 1 else (255, 255, 255)
            cv2.putText(overlay, f"{i}. {instruction}",
                       (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw reference name
        cv2.putText(overlay, f"Reference: {reference['name']}",
                   (10, frame.shape[0] - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.putText(overlay, reference['description'],
                   (10, frame.shape[0] - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return overlay
