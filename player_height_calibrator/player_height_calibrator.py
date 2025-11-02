"""
Player Height-Based Calibration
Dynamically calibrates distance using player bounding box height.
Useful when field features (center circle, penalty box) are not visible due to zoom.
"""

import numpy as np
import cv2

class PlayerHeightCalibrator:
    """
    Calibrates field measurements using player height as reference.
    Assumes average player height of 1.75m (175cm).

    This provides a dynamic calibration that adapts to camera zoom changes.
    """

    def __init__(self, avg_player_height_meters=1.8, calibration_interval=10):
        """
        Args:
            avg_player_height_meters: Average player height in meters (default: 1.75m)
            calibration_interval: How often to recalibrate (in frames, default: 10)
        """
        self.avg_player_height_meters = avg_player_height_meters
        self.calibration_interval = calibration_interval

        # Store scale factors per frame
        self.scale_factors = {}  # frame_num -> pixels_per_meter
        self.last_calibration_frame = -1

    def select_reference_players(self, player_tracks, frame_num, n_players=3):
        """
        Select best players for height calibration.
        Criteria:
        - Standing upright (bbox height > width)
        - Not occluded (reasonable bbox size)
        - Visible and tracked

        Returns list of player_ids suitable for calibration
        """
        if frame_num not in range(len(player_tracks)):
            return []

        frame_players = player_tracks[frame_num]
        candidates = []

        for player_id, track in frame_players.items():
            bbox = track.get('bbox')
            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            # Filter criteria
            # 1. Standing upright: height should be > 1.5 * width
            if height < 1.5 * width:
                continue

            # 2. Reasonable size (not too small = far away, not too large = close-up)
            if height < 40 or height > 400:
                continue

            # 3. Not at edge of frame (likely partially visible)
            # Assuming we have frame dimensions, skip if too close to edge
            # For now, just use bbox coordinates

            candidates.append({
                'player_id': player_id,
                'bbox': bbox,
                'height': height,
                'width': width,
                'aspect_ratio': height / width if width > 0 else 0
            })

        # Sort by aspect ratio (prefer most upright players)
        candidates.sort(key=lambda x: x['aspect_ratio'], reverse=True)

        # Return top n_players
        return candidates[:n_players]

    def calculate_scale_from_player(self, bbox):
        """
        Calculate pixels-per-meter scale from player bounding box.

        Args:
            bbox: [x1, y1, x2, y2] bounding box

        Returns:
            pixels_per_meter: Scale factor
        """
        x1, y1, x2, y2 = bbox
        bbox_height_pixels = y2 - y1

        # Player bbox height corresponds to approximately full height
        # (from feet to head)
        pixels_per_meter = bbox_height_pixels / self.avg_player_height_meters

        return pixels_per_meter

    def calibrate_frame(self, player_tracks, frame_num):
        """
        Calibrate scale factor for a specific frame using player height.

        Returns:
            scale_factor (pixels_per_meter) or None if calibration failed
        """
        reference_players = self.select_reference_players(player_tracks, frame_num)

        if len(reference_players) == 0:
            return None

        # Calculate scale from each player and take median (robust to outliers)
        scales = []
        for player in reference_players:
            scale = self.calculate_scale_from_player(player['bbox'])
            scales.append(scale)

        median_scale = np.median(scales)
        return median_scale

    def get_scale_for_frame(self, player_tracks, frame_num):
        """
        Get or calculate scale factor for a frame.
        Uses caching and interpolation for efficiency.

        Returns:
            pixels_per_meter scale factor
        """
        # If we have cached value, use it
        if frame_num in self.scale_factors:
            return self.scale_factors[frame_num]

        # If it's time to recalibrate or first frame
        if (frame_num - self.last_calibration_frame >= self.calibration_interval or
            self.last_calibration_frame == -1):

            scale = self.calibrate_frame(player_tracks, frame_num)

            if scale is not None:
                self.scale_factors[frame_num] = scale
                self.last_calibration_frame = frame_num
                return scale

        # Otherwise, interpolate from nearest calibrated frames
        return self.interpolate_scale(frame_num)

    def interpolate_scale(self, frame_num):
        """
        Interpolate scale factor from nearby calibrated frames.
        """
        if len(self.scale_factors) == 0:
            return None

        calibrated_frames = sorted(self.scale_factors.keys())

        # Find nearest calibrated frames
        before = [f for f in calibrated_frames if f <= frame_num]
        after = [f for f in calibrated_frames if f > frame_num]

        if len(before) == 0:
            # Use first available
            return self.scale_factors[after[0]]
        elif len(after) == 0:
            # Use last available
            return self.scale_factors[before[-1]]
        else:
            # Interpolate between before and after
            f1 = before[-1]
            f2 = after[0]
            s1 = self.scale_factors[f1]
            s2 = self.scale_factors[f2]

            # Linear interpolation
            weight = (frame_num - f1) / (f2 - f1) if f2 != f1 else 0
            interpolated_scale = s1 + weight * (s2 - s1)

            return interpolated_scale

    def calculate_distance(self, point1, point2, scale_factor):
        """
        Calculate real-world distance between two pixel points.

        Args:
            point1: (x, y) pixel coordinates
            point2: (x, y) pixel coordinates
            scale_factor: pixels per meter

        Returns:
            distance in meters
        """
        if scale_factor is None or scale_factor == 0:
            return None

        pixel_distance = np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
        real_distance = pixel_distance / scale_factor

        return real_distance

    def add_player_height_calibration_to_tracks(self, tracks):
        """
        Add scale factors to track data for later use.
        This pre-calculates scale factors for all frames.
        """
        player_tracks = tracks['players']

        print("Calibrating using player height...")

        # Calibrate at intervals
        for frame_num in range(len(player_tracks)):
            scale = self.get_scale_for_frame(player_tracks, frame_num)

            if frame_num % 100 == 0:
                if scale:
                    print(f"Frame {frame_num}: Scale = {scale:.2f} px/m")
                else:
                    print(f"Frame {frame_num}: No calibration available")

        print(f"Player height calibration complete. {len(self.scale_factors)} frames calibrated.")

    def draw_calibration_info(self, frame, frame_num, position=(10, 60)):
        """
        Draw calibration information on frame for debugging.
        """
        scale = self.scale_factors.get(frame_num)

        if scale is None:
            scale = self.interpolate_scale(frame_num)

        if scale is not None:
            # Calculate meters per 100 pixels for display
            meters_per_100px = 100 / scale

            cv2.putText(frame, f"Scale: {scale:.1f} px/m ({meters_per_100px:.2f}m/100px)",
                       position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Show if this is interpolated or measured
            if frame_num in self.scale_factors:
                cv2.putText(frame, "MEASURED",
                           (position[0], position[1] + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                cv2.putText(frame, "INTERPOLATED",
                           (position[0], position[1] + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        return frame
