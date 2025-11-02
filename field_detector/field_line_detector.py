import cv2
import numpy as np
from sklearn.cluster import DBSCAN

class FieldLineDetector:
    def __init__(self):
        # Standard football pitch dimensions (meters)
        self.pitch_length = 105  # Length
        self.pitch_width = 68    # Width
        self.penalty_box_length = 16.5
        self.penalty_box_width = 40.3
        self.goal_area_length = 5.5
        self.goal_area_width = 18.3
        self.center_circle_radius = 9.15

    def preprocess_frame(self, frame):
        """Preprocess frame to enhance white field lines"""
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create mask for white lines (high value, low saturation)
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)

        # Also try grayscale threshold
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, white_mask_gray = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # Combine masks
        combined_mask = cv2.bitwise_or(white_mask, white_mask_gray)

        # Morphological operations to clean up
        kernel = np.ones((3,3), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

        return combined_mask

    def detect_lines(self, mask):
        """Detect lines using Hough Line Transform"""
        # Edge detection
        edges = cv2.Canny(mask, 50, 150, apertureSize=3)

        # Detect lines using probabilistic Hough transform
        lines = cv2.HoughLinesP(edges,
                                rho=1,
                                theta=np.pi/180,
                                threshold=50,
                                minLineLength=50,
                                maxLineGap=10)

        return lines, edges

    def filter_and_cluster_lines(self, lines, frame_shape):
        """Filter out non-field lines and cluster similar lines"""
        if lines is None:
            return []

        # Convert to standard format
        line_list = []
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # Calculate line properties
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            angle = np.arctan2(y2-y1, x2-x1) * 180 / np.pi

            # Filter by length (keep longer lines)
            if length > 30:
                line_list.append({
                    'coords': (x1, y1, x2, y2),
                    'length': length,
                    'angle': angle,
                    'midpoint': ((x1+x2)/2, (y1+y2)/2)
                })

        return line_list

    def find_line_intersections(self, lines):
        """Find intersection points of lines (potential field keypoints)"""
        intersections = []

        for i, line1 in enumerate(lines):
            x1, y1, x2, y2 = line1['coords']

            for j, line2 in enumerate(lines[i+1:], i+1):
                x3, y3, x4, y4 = line2['coords']

                # Calculate intersection
                denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)

                if abs(denom) < 1e-6:  # Lines are parallel
                    continue

                t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
                u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom

                # Check if intersection is within line segments
                if 0 <= t <= 1 and 0 <= u <= 1:
                    ix = x1 + t * (x2 - x1)
                    iy = y1 + t * (y2 - y1)
                    intersections.append((int(ix), int(iy)))

        return intersections

    def cluster_points(self, points, eps=30):
        """Cluster nearby points to find robust keypoints"""
        if len(points) < 2:
            return points

        points_array = np.array(points)
        clustering = DBSCAN(eps=eps, min_samples=2).fit(points_array)

        # Get cluster centers
        clustered_points = []
        for label in set(clustering.labels_):
            if label == -1:  # Noise
                continue
            cluster_mask = clustering.labels_ == label
            cluster_points = points_array[cluster_mask]
            center = cluster_points.mean(axis=0)
            clustered_points.append(tuple(center.astype(int)))

        return clustered_points

    def detect_field_keypoints(self, frame):
        """Main method to detect field keypoints"""
        # Preprocess
        mask = self.preprocess_frame(frame)

        # Detect lines
        lines, edges = self.detect_lines(mask)

        # Filter and process lines
        filtered_lines = self.filter_and_cluster_lines(lines, frame.shape)

        # Find intersections
        intersections = self.find_line_intersections(filtered_lines)

        # Cluster intersection points
        keypoints = self.cluster_points(intersections)

        return {
            'keypoints': keypoints,
            'lines': filtered_lines,
            'mask': mask,
            'edges': edges
        }

    def visualize_detection(self, frame, detection_result):
        """Visualize detected lines and keypoints"""
        vis_frame = frame.copy()

        # Draw lines
        for line in detection_result['lines']:
            x1, y1, x2, y2 = line['coords']
            cv2.line(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw keypoints
        for kp in detection_result['keypoints']:
            cv2.circle(vis_frame, kp, 8, (0, 0, 255), -1)
            cv2.circle(vis_frame, kp, 12, (255, 255, 0), 2)

        return vis_frame
