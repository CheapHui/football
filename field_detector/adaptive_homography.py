import cv2
import numpy as np
from sklearn.cluster import DBSCAN

class AdaptiveHomography:
    """
    Handles dynamic homography for videos with camera zoom.
    Updates homography based on detected field features per frame.
    """

    def __init__(self):
        # Reference homography from calibration
        self.reference_homography = None
        self.reference_keypoints = None

        # Per-frame homographies
        self.frame_homographies = {}

        # Zoom detection parameters
        self.zoom_threshold = 0.15  # 15% change triggers recalculation
        self.last_scale = 1.0

        # Standard field dimensions (meters)
        self.penalty_box_length = 16.5
        self.penalty_box_width = 40.3

    def set_reference_calibration(self, H, keypoints=None):
        """Set initial calibration from manual setup"""
        self.reference_homography = H
        self.reference_keypoints = keypoints

    def detect_zoom_change(self, current_frame, previous_frame):
        """
        Detect if camera has zoomed between frames.
        Returns zoom_factor (1.0 = no change, >1 = zoom in, <1 = zoom out)
        """
        if previous_frame is None:
            return 1.0

        # Convert to grayscale
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)

        # Detect ORB features
        orb = cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(prev_gray, None)
        kp2, des2 = orb.detectAndCompute(curr_gray, None)

        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return 1.0

        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)

        if len(matches) < 10:
            return 1.0

        # Calculate distance changes (indicates zoom)
        distances_prev = []
        distances_curr = []

        for i, m1 in enumerate(matches[:20]):
            for m2 in matches[i+1:i+10]:
                pt1_prev = kp1[m1.queryIdx].pt
                pt2_prev = kp1[m2.queryIdx].pt
                dist_prev = np.linalg.norm(np.array(pt1_prev) - np.array(pt2_prev))

                pt1_curr = kp2[m1.trainIdx].pt
                pt2_curr = kp2[m2.trainIdx].pt
                dist_curr = np.linalg.norm(np.array(pt1_curr) - np.array(pt2_curr))

                if dist_prev > 10:  # Ignore very close points
                    distances_prev.append(dist_prev)
                    distances_curr.append(dist_curr)

        if not distances_prev:
            return 1.0

        # Calculate median scale change
        scale_factors = np.array(distances_curr) / np.array(distances_prev)
        zoom_factor = np.median(scale_factors)

        return zoom_factor

    def detect_field_keypoints_in_frame(self, frame):
        """Detect field line keypoints in current frame"""
        from .field_line_detector import FieldLineDetector

        detector = FieldLineDetector()
        result = detector.detect_field_keypoints(frame)

        return result['keypoints']

    def match_keypoints_to_reference(self, current_keypoints, reference_keypoints):
        """
        Match detected keypoints to reference keypoints.
        Returns matched pairs.
        """
        if not current_keypoints or not reference_keypoints:
            return []

        # Simple nearest neighbor matching
        matches = []
        used_ref = set()

        for curr_kp in current_keypoints:
            best_dist = float('inf')
            best_ref_idx = None

            for ref_idx, ref_kp in enumerate(reference_keypoints):
                if ref_idx in used_ref:
                    continue

                dist = np.linalg.norm(np.array(curr_kp) - np.array(ref_kp))

                if dist < best_dist and dist < 100:  # Within 100 pixels
                    best_dist = dist
                    best_ref_idx = ref_idx

            if best_ref_idx is not None:
                matches.append((curr_kp, reference_keypoints[best_ref_idx]))
                used_ref.add(best_ref_idx)

        return matches

    def calculate_scale_from_keypoints(self, current_keypoints):
        """
        Calculate current scale relative to reference.
        Uses penalty box width as reference.
        """
        if len(current_keypoints) < 4:
            return 1.0

        # Estimate penalty box width in pixels
        # This is simplified - in practice, need to identify which points are penalty box
        keypoints_array = np.array(current_keypoints)

        # Find bounding box
        x_coords = keypoints_array[:, 0]
        y_coords = keypoints_array[:, 1]

        width = np.max(x_coords) - np.min(x_coords)
        height = np.max(y_coords) - np.min(y_coords)

        # Average dimension
        current_dimension = (width + height) / 2

        # Store or compare with reference
        if not hasattr(self, 'reference_dimension'):
            self.reference_dimension = current_dimension
            return 1.0

        scale = current_dimension / self.reference_dimension
        return scale

    def update_homography_for_zoom(self, H_ref, zoom_factor, frame_center):
        """
        Update homography matrix to account for zoom.
        Adjusts scaling while keeping center point fixed.
        """
        if H_ref is None:
            return None

        # Create scaling matrix around center
        cx, cy = frame_center

        # Decompose homography to adjust scale
        # H_new = T * S * T_inv * H_ref
        # where T translates to center, S scales, T_inv translates back

        T = np.array([
            [1, 0, -cx],
            [0, 1, -cy],
            [0, 0, 1]
        ], dtype=np.float32)

        T_inv = np.array([
            [1, 0, cx],
            [0, 1, cy],
            [0, 0, 1]
        ], dtype=np.float32)

        S = np.array([
            [1/zoom_factor, 0, 0],
            [0, 1/zoom_factor, 0],
            [0, 0, 1]
        ], dtype=np.float32)

        # Combine transformations
        H_adjusted = T_inv @ S @ T @ H_ref

        return H_adjusted

    def get_homography_for_frame(self, frame_num, frame, previous_frame=None):
        """
        Get appropriate homography for current frame.
        Adapts to zoom changes.
        """
        # Check if we already calculated this frame
        if frame_num in self.frame_homographies:
            return self.frame_homographies[frame_num]

        # If no reference, can't proceed
        if self.reference_homography is None:
            return None

        # Detect zoom change
        zoom_factor = 1.0
        if previous_frame is not None:
            zoom_factor = self.detect_zoom_change(frame, previous_frame)

        # Check if zoom change is significant
        if abs(zoom_factor - self.last_scale) > self.zoom_threshold:
            print(f"Frame {frame_num}: Zoom detected (factor: {zoom_factor:.2f})")

            # Update homography for new zoom level
            frame_center = (frame.shape[1] // 2, frame.shape[0] // 2)
            H_adjusted = self.update_homography_for_zoom(
                self.reference_homography,
                zoom_factor,
                frame_center
            )

            self.last_scale = zoom_factor
            self.frame_homographies[frame_num] = H_adjusted

            return H_adjusted
        else:
            # Use previous homography (or reference)
            if frame_num > 0 and (frame_num - 1) in self.frame_homographies:
                H = self.frame_homographies[frame_num - 1]
            else:
                H = self.reference_homography

            self.frame_homographies[frame_num] = H
            return H

    def calculate_adaptive_homographies(self, video_frames, sample_rate=5):
        """
        Pre-calculate homographies for video with zoom.
        Samples frames to detect zoom changes.
        """
        print("Calculating adaptive homographies for zoom...")

        previous_frame = None

        for frame_num in range(0, len(video_frames), sample_rate):
            frame = video_frames[frame_num]

            H = self.get_homography_for_frame(frame_num, frame, previous_frame)

            # Interpolate homographies for frames in between
            if frame_num > 0:
                prev_sample = frame_num - sample_rate
                if prev_sample in self.frame_homographies:
                    self._interpolate_homographies(prev_sample, frame_num)

            previous_frame = frame

        # Fill remaining frames
        last_frame = len(video_frames) - 1
        last_sampled = (last_frame // sample_rate) * sample_rate
        if last_sampled < last_frame:
            self._fill_remaining_frames(last_sampled, last_frame)

        print(f"Calculated homographies for {len(self.frame_homographies)} frames")

    def _interpolate_homographies(self, start_frame, end_frame):
        """Interpolate homographies between sampled frames"""
        if start_frame not in self.frame_homographies or end_frame not in self.frame_homographies:
            return

        H_start = self.frame_homographies[start_frame]
        H_end = self.frame_homographies[end_frame]

        # Linear interpolation of homography elements
        for frame_num in range(start_frame + 1, end_frame):
            alpha = (frame_num - start_frame) / (end_frame - start_frame)
            H_interp = (1 - alpha) * H_start + alpha * H_end
            self.frame_homographies[frame_num] = H_interp

    def _fill_remaining_frames(self, last_sampled, last_frame):
        """Fill homographies for remaining frames"""
        if last_sampled in self.frame_homographies:
            H = self.frame_homographies[last_sampled]
            for frame_num in range(last_sampled + 1, last_frame + 1):
                self.frame_homographies[frame_num] = H
