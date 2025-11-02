"""
Field Calibration Tool - Multi-Reference Support
Run this script to manually calibrate the field homography for accurate distance measurements.

Usage:
    python calibrate_field.py input_videos/trial.mp4 [--reference center_circle]

Available References:
    - penalty_box (default): Use penalty box corners
    - center_circle: Use center circle (best for wide angles)
    - center_circle_and_halfway: Center circle + halfway line
    - goal_area: Goal area (6-yard box)
    - penalty_spot_and_circle: Penalty spot and arc

Instructions:
    1. Choose your reference (or let auto-detect)
    2. Click 4 reference points in order
    3. Press 's' to save the calibration
    4. Press 'r' to reset and try again
    5. Press 'c' to change reference
    6. Press 'q' to quit
"""

import cv2
import numpy as np
import pickle
import sys
from field_detector import HomographyEstimator
from field_detector.calibration_references import CalibrationReferences

class FieldCalibrator:
    def __init__(self, video_path, reference_name='penalty_box'):
        self.video_path = video_path
        self.points = []
        self.frame = None
        self.original_frame = None
        self.homography = None

        # Multi-reference support
        self.references = CalibrationReferences()
        self.current_reference_name = reference_name
        self.load_reference(reference_name)

    def load_reference(self, reference_name):
        """Load a calibration reference"""
        reference = self.references.get_reference_by_name(reference_name)

        if not reference:
            print(f"Warning: Reference '{reference_name}' not found. Using penalty_box.")
            reference_name = 'penalty_box'
            reference = self.references.get_reference_by_name(reference_name)

        self.current_reference_name = reference_name
        self.field_points = reference['points']
        self.point_labels = reference['instructions']
        self.reference_info = reference

    def list_available_references(self):
        """Show all available calibration references"""
        print("\n=== Available Calibration References ===")
        refs = self.references.get_all_references()
        for i, (name, ref) in enumerate(refs.items(), 1):
            print(f"{i}. {name}")
            print(f"   {ref['name']}")
            print(f"   {ref['description']}\n")

    def change_reference(self):
        """Interactive reference change"""
        self.list_available_references()
        refs_list = list(self.references.get_all_references().keys())

        print("Enter reference number or name:")
        choice = input("> ").strip()

        try:
            # Try as number first
            idx = int(choice) - 1
            if 0 <= idx < len(refs_list):
                new_ref = refs_list[idx]
            else:
                print("Invalid number")
                return
        except ValueError:
            # Try as name
            if choice in refs_list:
                new_ref = choice
            else:
                print("Invalid reference name")
                return

        self.load_reference(new_ref)
        self.reset()
        print(f"\nSwitched to: {self.reference_info['name']}")

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x, y))
            print(f"Point {len(self.points)}: ({x}, {y}) - {self.point_labels[len(self.points)-1]}")

            # Draw point on frame
            cv2.circle(self.frame, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(self.frame, str(len(self.points)), (x+10, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # If we have all 4 points, draw the quadrilateral
            if len(self.points) == 4:
                pts = np.array(self.points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(self.frame, [pts], True, (0, 255, 0), 2)

                # Calculate homography
                estimator = HomographyEstimator()
                self.homography = estimator.estimate_homography_from_manual_points(
                    self.points, self.field_points
                )
                print("\nHomography calculated!")
                print("Press 's' to save, 'r' to reset, 'q' to quit")

    def reset(self):
        self.points = []
        if self.original_frame is not None:
            self.frame = self.original_frame.copy()
            # Add reference overlay
            self.frame = self.references.visualize_reference_overlay(self.frame, self.current_reference_name)

        self.homography = None
        print(f"\nReset! Using reference: {self.reference_info['name']}")
        print("Click 4 points in order:")
        for i, label in enumerate(self.point_labels, 1):
            print(f"{i}. {label}")

    def save_calibration(self):
        if self.homography is None:
            print("No calibration to save!")
            return

        # Validate points
        is_valid, message = self.references.validate_reference_points(
            self.points, self.current_reference_name
        )

        if not is_valid:
            print(f"\nWarning: {message}")
            print("Do you want to save anyway? (y/n)")
            choice = input("> ").strip().lower()
            if choice != 'y':
                print("Calibration not saved.")
                return

        # Save homography matrix and metadata
        calibration_data = {
            'homography': self.homography,
            'reference_type': self.current_reference_name,
            'reference_name': self.reference_info['name'],
            'pixel_points': self.points,
            'field_points': self.field_points
        }

        output_path = 'field_homography.pkl'
        with open(output_path, 'wb') as f:
            pickle.dump(calibration_data, f)

        print(f"\nCalibration saved to {output_path}")
        print(f"Reference used: {self.reference_info['name']}")

        # Test the homography
        print("\nTesting homography with your points:")
        estimator = HomographyEstimator()
        for i, (pixel_pt, field_pt) in enumerate(zip(self.points, self.field_points)):
            transformed = estimator.transform_point(pixel_pt, self.homography)
            error = np.sqrt((transformed[0] - field_pt[0])**2 +
                          (transformed[1] - field_pt[1])**2)
            print(f"Point {i+1}: Pixel {pixel_pt} -> Field {transformed} (error: {error:.2f}m)")

    def run(self):
        # Read first frame
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            print(f"Error: Could not read video {self.video_path}")
            return

        self.original_frame = frame
        self.frame = frame.copy()

        # Add reference overlay
        self.frame = self.references.visualize_reference_overlay(self.frame, self.current_reference_name)

        # Create window
        cv2.namedWindow('Field Calibration')
        cv2.setMouseCallback('Field Calibration', self.mouse_callback)

        print("\n=== Field Calibration Tool - Multi-Reference ===")
        print(f"Video: {self.video_path}")
        print(f"\nCurrent Reference: {self.reference_info['name']}")
        print(f"{self.reference_info['description']}")
        print("\nClick 4 points in this order:")
        for i, label in enumerate(self.point_labels, 1):
            print(f"{i}. {label}")
        print("\nControls:")
        print("  's' - Save calibration")
        print("  'r' - Reset points")
        print("  'c' - Change reference type")
        print("  'q' - Quit")

        while True:
            cv2.imshow('Field Calibration', self.frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                self.reset()
            elif key == ord('c'):
                cv2.destroyAllWindows()
                self.change_reference()
                cv2.namedWindow('Field Calibration')
                cv2.setMouseCallback('Field Calibration', self.mouse_callback)
            elif key == ord('s'):
                self.save_calibration()

        cv2.destroyAllWindows()

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Field Calibration Tool with Multi-Reference Support')
    parser.add_argument('video_path', help='Path to input video')
    parser.add_argument('--reference', '-r', default='penalty_box',
                       choices=['penalty_box', 'center_circle', 'center_circle_and_halfway',
                               'goal_area', 'penalty_spot_and_circle', 'corner_to_penalty'],
                       help='Calibration reference to use (default: penalty_box)')
    parser.add_argument('--list-references', '-l', action='store_true',
                       help='List all available references and exit')

    args = parser.parse_args()

    if args.list_references:
        refs = CalibrationReferences()
        print("\n=== Available Calibration References ===\n")
        for name, ref in refs.get_all_references().items():
            print(f"• {name}")
            print(f"  Name: {ref['name']}")
            print(f"  {ref['description']}\n")
        sys.exit(0)

    calibrator = FieldCalibrator(args.video_path, reference_name=args.reference)
    calibrator.run()
