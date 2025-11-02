from sklearn.cluster import KMeans
import numpy as np
from collections import defaultdict, Counter

class TeamAssigner:
    def __init__(self, use_temporal_consistency=True, voting_window=10):
        """
        Enhanced Team Assigner with temporal consistency.

        Args:
            use_temporal_consistency: Enable multi-frame voting for stable assignments
            voting_window: Number of frames to use for team assignment voting
        """
        self.team_colors = {}
        self.player_team_dict = {}
        self.use_temporal_consistency = use_temporal_consistency
        self.voting_window = voting_window

        # Track team assignment history for each player
        self.player_team_history = defaultdict(list)  # {player_id: [team_assignments]}

        # Common referee colors in BGR format (black, yellow, red, bright colors)
        self.referee_colors = [
            np.array([0, 0, 0]),      # Black
            np.array([0, 255, 255]),  # Yellow
            np.array([0, 255, 0]),    # Green
            np.array([0, 0, 255]),    # Red
        ]

        # Goalkeeper detection (typically different colors)
        self.potential_goalkeeper_ids = set()

        # Statistics
        self.assignment_confidence = {}  # {player_id: confidence_score}
    
    def get_clustering_model(self,image):
        # Reshape the image to 2D array
        image_2d = image.reshape(-1,3)

        # Preform K-means with 2 clusters
        # Increased n_init for better stability and consistency
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(image_2d)

        return kmeans

    def get_player_color(self, frame, bbox, enhanced=True):
        """
        Extract player jersey color with improved accuracy.

        Args:
            frame: Video frame
            bbox: Player bounding box [x1, y1, x2, y2]
            enhanced: Use enhanced color extraction (removes background/skin)

        Returns:
            player_color: BGR color array or None
        """
        image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]

        # Check if image region is valid
        if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
            return None

        # Extract middle section (torso area) - from 20% to 60% of height
        # This focuses on jersey and avoids head/legs
        height = image.shape[0]
        width = image.shape[1]
        start_y = int(height * 0.2)
        end_y = int(height * 0.6)

        # Also focus on center horizontally (avoid background)
        start_x = int(width * 0.2)
        end_x = int(width * 0.8)

        torso_image = image[start_y:end_y, start_x:end_x]

        if torso_image.size == 0 or torso_image.shape[0] == 0 or torso_image.shape[1] == 0:
            return None

        if enhanced:
            # Enhanced mode: Filter out skin tones and background
            torso_image = self._remove_skin_and_background(torso_image)

            if torso_image.size == 0:
                # Fallback to non-enhanced if filtering removed everything
                torso_image = image[start_y:end_y, start_x:end_x]

        # Get Clustering model
        kmeans = self.get_clustering_model(torso_image)

        # Get the cluster labels for each pixel
        labels = kmeans.labels_

        # Reshape the labels to the image shape
        clustered_image = labels.reshape(torso_image.shape[0], torso_image.shape[1])

        # Get the player cluster by choosing the cluster with more pixels
        # Assumption: Jersey color dominates the torso region
        cluster_counts = [np.sum(clustered_image == 0), np.sum(clustered_image == 1)]
        player_cluster = np.argmax(cluster_counts)

        player_color = kmeans.cluster_centers_[player_cluster]

        return player_color

    def _remove_skin_and_background(self, image):
        """
        Remove skin tones and green background (field) from image.

        Args:
            image: BGR image

        Returns:
            filtered_image: Image with skin/field pixels removed
        """
        # Convert to HSV for better color filtering
        import cv2
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Define skin tone range in HSV
        lower_skin = np.array([0, 20, 70])
        upper_skin = np.array([20, 255, 255])
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Define green field range in HSV
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)

        # Combine masks (remove skin and green)
        combined_mask = cv2.bitwise_or(skin_mask, green_mask)

        # Invert mask to keep only jersey pixels
        jersey_mask = cv2.bitwise_not(combined_mask)

        # Apply mask
        filtered_image = image.copy()
        filtered_image[jersey_mask == 0] = [0, 0, 0]  # Set removed pixels to black

        # Remove black pixels for clustering
        non_black_pixels = filtered_image[np.any(filtered_image != [0, 0, 0], axis=-1)]

        if len(non_black_pixels) > 10:  # Need at least 10 pixels
            return non_black_pixels.reshape(-1, 1, 3)
        else:
            return image  # Fallback to original


    def assign_team_color(self, frame, player_detections):
        """
        Assign team colors based on player detections from a single frame.

        Args:
            frame: Video frame
            player_detections: Dictionary of player detections {player_id: {bbox, ...}}

        Returns:
            bool: True if successful, False otherwise
        """
        player_colors = []
        for _, player_detection in player_detections.items():
            bbox = player_detection["bbox"]
            player_color = self.get_player_color(frame, bbox)
            if player_color is not None:
                player_colors.append(player_color)

        # Ensure player_colors is a non-empty, homogeneous numpy array
        import numpy as np
        player_colors = np.array(player_colors)
        if player_colors.shape[0] < 2 or player_colors.shape[1] != 3:
            # Not enough valid player colors or wrong shape, skip clustering
            # Set default empty kmeans and leave team_colors empty
            self.kmeans = None
            self.team_colors = {}
            return False

        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=42)
        kmeans.fit(player_colors)

        self.kmeans = kmeans

        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]
        return True

    def assign_team_color_multi_frame(self, frames, player_tracks, max_frames=50):
        """
        Enhanced team color assignment using multiple frames for better accuracy.

        Args:
            frames: List of video frames
            player_tracks: List of player detections per frame [{player_id: {bbox, ...}}, ...]
            max_frames: Maximum number of frames to use for color sampling

        Returns:
            bool: True if successful, False otherwise
        """
        player_colors = []
        frames_used = 0

        # Sample from multiple frames
        for frame_idx in range(min(len(frames), max_frames)):
            frame = frames[frame_idx]
            frame_players = player_tracks[frame_idx] if frame_idx < len(player_tracks) else {}

            if len(frame_players) == 0:
                continue

            frames_used += 1

            # Extract colors from players in this frame
            for _, player_detection in frame_players.items():
                bbox = player_detection.get("bbox")
                if bbox is None:
                    continue

                # Try enhanced mode first
                player_color = self.get_player_color(frame, bbox, enhanced=True)

                # Fallback to non-enhanced if needed
                if player_color is None:
                    player_color = self.get_player_color(frame, bbox, enhanced=False)

                if player_color is not None:
                    player_colors.append(player_color)

        print(f"   Collected {len(player_colors)} player colors from {frames_used} frames")

        # Ensure we have enough colors
        if len(player_colors) < 4:
            print(f"   ✗ Not enough player colors ({len(player_colors)}). Need at least 4.")
            self.kmeans = None
            self.team_colors = {}
            return False

        # Convert to numpy array
        player_colors = np.array(player_colors)

        # Perform clustering
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=42)
        kmeans.fit(player_colors)

        self.kmeans = kmeans
        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]

        print(f"   ✓ Team colors assigned successfully")
        print(f"   Team 1 color (BGR): {self.team_colors[1]}")
        print(f"   Team 2 color (BGR): {self.team_colors[2]}")

        return True

    def is_referee_color(self, color, threshold=80):
        """Check if a color is similar to common referee colors"""
        for ref_color in self.referee_colors:
            distance = np.linalg.norm(color - ref_color)
            if distance < threshold:
                return True
        return False

    def get_player_team(self, frame, player_bbox, player_id, use_voting=None):
        """
        Get player team assignment with optional temporal voting.

        Args:
            frame: Current video frame
            player_bbox: Player bounding box
            player_id: Player ID
            use_voting: Override temporal consistency setting

        Returns:
            team_id: Team assignment (1 or 2, or -1 for unknown)
        """
        if use_voting is None:
            use_voting = self.use_temporal_consistency

        # Extract player color
        player_color = self.get_player_color(frame, player_bbox)
        if player_color is None:
            # Try to use previous assignment if available
            if player_id in self.player_team_dict:
                return self.player_team_dict[player_id]
            return -1

        # If kmeans hasn't been created, return unknown
        if not hasattr(self, 'kmeans') or self.kmeans is None:
            return -1

        # Get raw team prediction
        raw_team_id = self.kmeans.predict(player_color.reshape(1, -1))[0]
        raw_team_id += 1  # Convert to 1 or 2

        if not use_voting:
            # Simple assignment without voting
            self.player_team_dict[player_id] = raw_team_id
            return raw_team_id

        # Temporal consistency with voting
        # Add to history
        self.player_team_history[player_id].append(raw_team_id)

        # Keep only recent history
        if len(self.player_team_history[player_id]) > self.voting_window:
            self.player_team_history[player_id] = self.player_team_history[player_id][-self.voting_window:]

        # Majority voting
        if len(self.player_team_history[player_id]) >= 3:
            # Count votes
            vote_counts = Counter(self.player_team_history[player_id])
            most_common_team, vote_count = vote_counts.most_common(1)[0]

            # Calculate confidence
            confidence = vote_count / len(self.player_team_history[player_id])
            self.assignment_confidence[player_id] = confidence

            # If confident (>60% votes), use majority
            if confidence >= 0.6:
                final_team_id = most_common_team
            else:
                # Not confident, use previous if available
                if player_id in self.player_team_dict:
                    final_team_id = self.player_team_dict[player_id]
                else:
                    final_team_id = most_common_team
        else:
            # Not enough history
            if player_id in self.player_team_dict:
                # Keep previous assignment
                final_team_id = self.player_team_dict[player_id]
            else:
                # Use raw prediction
                final_team_id = raw_team_id

        # Update dictionary
        self.player_team_dict[player_id] = final_team_id

        return final_team_id

    def get_assignment_confidence(self, player_id):
        """Get confidence score for player's team assignment"""
        return self.assignment_confidence.get(player_id, 0.0)

    def get_statistics(self):
        """Get team assignment statistics"""
        if not self.assignment_confidence:
            return {
                'total_players': len(self.player_team_dict),
                'avg_confidence': 0.0,
                'team_1_count': sum(1 for t in self.player_team_dict.values() if t == 1),
                'team_2_count': sum(1 for t in self.player_team_dict.values() if t == 2),
                'unknown_count': sum(1 for t in self.player_team_dict.values() if t == -1)
            }

        confidences = list(self.assignment_confidence.values())
        avg_confidence = np.mean(confidences) if confidences else 0.0

        return {
            'total_players': len(self.player_team_dict),
            'avg_confidence': float(avg_confidence),
            'confident_players': sum(1 for c in confidences if c >= 0.8),
            'team_1_count': sum(1 for t in self.player_team_dict.values() if t == 1),
            'team_2_count': sum(1 for t in self.player_team_dict.values() if t == 2),
            'unknown_count': sum(1 for t in self.player_team_dict.values() if t == -1)
        }
