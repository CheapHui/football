import cv2
import numpy as np
from sklearn.preprocessing import normalize

class AppearanceExtractor:
    """
    Extract visual appearance features from player bounding boxes.
    Uses jersey color histogram and spatial features for re-identification.
    """

    def __init__(self):
        # Color histogram parameters - RGB
        self.hist_bins_rgb = [8, 8, 8]  # RGB bins
        self.hist_range_rgb = [0, 256, 0, 256, 0, 256]

        # HSV parameters (more robust to lighting changes)
        self.hist_bins_hsv = [12, 8, 8]  # Hue, Saturation, Value
        self.hist_range_hsv = [0, 180, 0, 256, 0, 256]

    def extract_features(self, frame, bbox, team_color=None):
        """
        Extract appearance features from player region.

        Args:
            frame: Video frame
            bbox: [x1, y1, x2, y2] bounding box
            team_color: Optional team color for filtering

        Returns:
            feature_vector: Normalized feature vector
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Extract player region
        player_region = frame[y1:y2, x1:x2]

        if player_region.size == 0 or player_region.shape[0] == 0 or player_region.shape[1] == 0:
            # Return zero vector if invalid region
            return np.zeros(512 + 768 + 256)  # RGB hist + HSV hist + spatial features

        # 1. Extract jersey color features (RGB) - focus on torso
        rgb_features = self._extract_color_features_rgb(player_region)

        # 2. Extract jersey color features (HSV) - more robust to lighting
        hsv_features = self._extract_color_features_hsv(player_region)

        # 3. Extract spatial features (body shape/aspect ratio)
        spatial_features = self._extract_spatial_features(player_region, bbox)

        # Combine features
        feature_vector = np.concatenate([rgb_features, hsv_features, spatial_features])

        # Normalize
        feature_vector = normalize(feature_vector.reshape(1, -1))[0]

        return feature_vector

    def _extract_color_features_rgb(self, player_region):
        """Extract RGB color histogram from jersey region (torso)"""
        height = player_region.shape[0]

        # Focus on torso (20%-60% of height) to get jersey color
        start_y = int(height * 0.2)
        end_y = int(height * 0.6)
        torso_region = player_region[start_y:end_y, :]

        if torso_region.size == 0:
            return np.zeros(512)  # 8*8*8 bins

        # Calculate 3D color histogram (RGB)
        hist = cv2.calcHist([torso_region], [0, 1, 2], None,
                           self.hist_bins_rgb, self.hist_range_rgb)

        # Flatten and normalize
        hist = hist.flatten()
        hist = hist / (np.sum(hist) + 1e-7)

        return hist

    def _extract_color_features_hsv(self, player_region):
        """Extract HSV color histogram from jersey region - more robust to lighting"""
        height = player_region.shape[0]

        # Focus on torso (20%-60% of height) to get jersey color
        start_y = int(height * 0.2)
        end_y = int(height * 0.6)
        torso_region = player_region[start_y:end_y, :]

        if torso_region.size == 0:
            return np.zeros(768)  # 12*8*8 bins

        # Convert to HSV color space
        torso_hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)

        # Calculate 3D color histogram (HSV)
        hist = cv2.calcHist([torso_hsv], [0, 1, 2], None,
                           self.hist_bins_hsv, self.hist_range_hsv)

        # Flatten and normalize
        hist = hist.flatten()
        hist = hist / (np.sum(hist) + 1e-7)

        return hist

    def _extract_spatial_features(self, player_region, bbox):
        """Extract spatial features (shape, aspect ratio, etc.)"""
        x1, y1, x2, y2 = bbox

        # Bounding box dimensions
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = height / (width + 1e-7)

        # Area
        area = width * height

        # Convert to grayscale for edge features
        gray = cv2.cvtColor(player_region, cv2.COLOR_BGR2GRAY) if len(player_region.shape) == 3 else player_region

        # Simple edge histogram (body contour)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.size + 1e-7)

        # Vertical projection (body silhouette)
        vertical_proj = np.sum(gray, axis=1)
        vertical_proj = vertical_proj / (np.max(vertical_proj) + 1e-7)

        # Resize to fixed length (128 features)
        vertical_proj_resized = cv2.resize(vertical_proj.reshape(-1, 1), (1, 128)).flatten()

        # Additional geometric features
        geometric_features = np.array([
            aspect_ratio,
            width / 100.0,  # Normalized width
            height / 100.0,  # Normalized height
            area / 10000.0,  # Normalized area
            edge_density
        ])

        # Combine: geometric (5) + vertical projection (128) = 133 features
        # Pad to 256 for consistency
        spatial_features = np.concatenate([geometric_features, vertical_proj_resized])
        spatial_features = np.pad(spatial_features, (0, 256 - len(spatial_features)), 'constant')

        return spatial_features[:256]

    def compute_similarity(self, features1, features2):
        """
        Compute similarity between two feature vectors.

        Args:
            features1, features2: Feature vectors

        Returns:
            similarity: Cosine similarity score (0-1)
        """
        if features1 is None or features2 is None:
            return 0.0

        # Cosine similarity
        similarity = np.dot(features1, features2) / (
            np.linalg.norm(features1) * np.linalg.norm(features2) + 1e-7
        )

        return max(0.0, similarity)  # Clip to [0, 1]

    def extract_team_filtered_features(self, frame, bbox, team_color):
        """
        Extract features with team color filtering for better discrimination.

        Args:
            frame: Video frame
            bbox: Bounding box
            team_color: BGR team color

        Returns:
            feature_vector: Features with team color emphasis
        """
        features = self.extract_features(frame, bbox, team_color)

        # Add team color distance as additional feature
        if team_color is not None:
            x1, y1, x2, y2 = map(int, bbox)
            player_region = frame[y1:y2, x1:x2]

            if player_region.size > 0:
                # Calculate mean color of torso
                height = player_region.shape[0]
                start_y = int(height * 0.2)
                end_y = int(height * 0.6)
                torso = player_region[start_y:end_y, :]

                if torso.size > 0:
                    mean_color = np.mean(torso, axis=(0, 1))
                    color_distance = np.linalg.norm(mean_color - team_color)
                    # Normalize color distance (0-1 range)
                    color_distance_norm = min(1.0, color_distance / 255.0)

                    # Append to features
                    features = np.append(features, color_distance_norm)

        return features
