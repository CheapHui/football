"""
Player Identification and Labeling Module

Provides functionality for:
- Jersey number detection using OCR
- Player name mapping system
- Manual player labeling interface
- Persistent player ID tracking across frames
"""

import os
import json
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

# Optional OCR import
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("Warning: pytesseract not available. Install with: pip install pytesseract pillow")

# Optional cv2 import
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("Warning: cv2 not available. Install with: pip install opencv-python")


class PlayerIdentifier:
    """
    Manages player identification through jersey numbers and name mapping.
    """

    def __init__(self, config_path='player_config.json', enable_ocr=True):
        """
        Args:
            config_path: Path to player configuration JSON file
            enable_ocr: Whether to enable OCR for jersey number detection
        """
        self.config_path = config_path
        self.enable_ocr = enable_ocr and TESSERACT_AVAILABLE and CV2_AVAILABLE

        # Player mappings
        self.player_names = {}  # {player_id: player_name}
        self.jersey_numbers = {}  # {player_id: jersey_number}
        self.player_positions = {}  # {player_id: position (e.g., "Forward", "Midfielder")}
        self.team_rosters = {1: {}, 2: {}}  # {team: {jersey_num: player_name}}

        # OCR cache to avoid repeated detection
        self.jersey_number_cache = {}  # {player_id: detected_number}

        # Load existing configuration if available
        self.load_configuration()

        if not self.enable_ocr:
            print("OCR disabled or dependencies not available. Using manual labeling only.")

    def load_configuration(self):
        """Load player configuration from JSON file."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                    self.player_names = config.get('player_names', {})
                    self.jersey_numbers = config.get('jersey_numbers', {})
                    self.player_positions = config.get('player_positions', {})
                    self.team_rosters = config.get('team_rosters', {1: {}, 2: {}})

                    # Convert string keys to integers for player_names and jersey_numbers
                    self.player_names = {int(k): v for k, v in self.player_names.items()}
                    self.jersey_numbers = {int(k): v for k, v in self.jersey_numbers.items()}
                    self.player_positions = {int(k): v for k, v in self.player_positions.items()}

                    # Convert team keys to integers
                    self.team_rosters = {int(k): v for k, v in self.team_rosters.items()}

                print(f"Loaded player configuration from {self.config_path}")
                print(f"  - {len(self.player_names)} named players")
                print(f"  - {len(self.jersey_numbers)} jersey numbers")
            except Exception as e:
                print(f"Error loading configuration: {e}")

    def save_configuration(self):
        """Save player configuration to JSON file."""
        config = {
            'player_names': self.player_names,
            'jersey_numbers': self.jersey_numbers,
            'player_positions': self.player_positions,
            'team_rosters': self.team_rosters
        }

        try:
            with open(self.config_path, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"Saved player configuration to {self.config_path}")
        except Exception as e:
            print(f"Error saving configuration: {e}")

    def detect_jersey_number(self, frame, bbox, player_id, force_redetect=False):
        """
        Detect jersey number using OCR.

        Args:
            frame: Video frame (numpy array)
            bbox: Player bounding box [x1, y1, x2, y2]
            player_id: Player ID
            force_redetect: Force re-detection even if cached

        Returns:
            int or None: Detected jersey number or None if detection fails
        """
        if not self.enable_ocr:
            return None

        # Check cache
        if not force_redetect and player_id in self.jersey_number_cache:
            return self.jersey_number_cache[player_id]

        try:
            x1, y1, x2, y2 = map(int, bbox)

            # Extract player region
            player_crop = frame[y1:y2, x1:x2]

            if player_crop.size == 0:
                return None

            # Focus on upper torso (jersey number usually on chest or back)
            height = y2 - y1
            upper_third = player_crop[:int(height * 0.4), :]

            # Preprocess for OCR
            gray = cv2.cvtColor(upper_third, cv2.COLOR_BGR2GRAY)

            # Enhance contrast
            gray = cv2.equalizeHist(gray)

            # Apply adaptive thresholding
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)

            # Invert if needed (white text on dark background)
            inverted = cv2.bitwise_not(binary)

            # Try both binary and inverted
            for img in [binary, inverted]:
                # Convert to PIL Image for pytesseract
                pil_img = Image.fromarray(img)

                # Configure Tesseract for digits only
                custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789'
                text = pytesseract.image_to_string(pil_img, config=custom_config)

                # Extract numbers
                numbers = re.findall(r'\d+', text)

                if numbers:
                    # Get the most likely number (1-99 for jersey numbers)
                    for num_str in numbers:
                        num = int(num_str)
                        if 1 <= num <= 99:
                            self.jersey_number_cache[player_id] = num
                            self.jersey_numbers[player_id] = num
                            return num

            return None

        except Exception as e:
            print(f"Error detecting jersey number for player {player_id}: {e}")
            return None

    def batch_detect_jersey_numbers(self, video_frames, tracks, sample_interval=100):
        """
        Batch detect jersey numbers across multiple frames.

        Args:
            video_frames: List of video frames
            tracks: Player tracking data
            sample_interval: Frames between detection attempts

        Returns:
            dict: {player_id: detected_jersey_number}
        """
        if not self.enable_ocr:
            print("OCR not available. Skipping jersey number detection.")
            return {}

        print(f"\n=== Jersey Number Detection ===")
        print(f"Sampling every {sample_interval} frames...")

        detected_numbers = {}

        for frame_num in range(0, len(tracks['players']), sample_interval):
            if frame_num >= len(video_frames):
                break

            frame = video_frames[frame_num]
            player_track = tracks['players'][frame_num]

            for player_id, track in player_track.items():
                if player_id in detected_numbers:
                    continue  # Already detected

                bbox = track['bbox']
                number = self.detect_jersey_number(frame, bbox, player_id)

                if number is not None:
                    detected_numbers[player_id] = number
                    print(f"  Player {player_id}: Jersey #{number}")

        print(f"Detected {len(detected_numbers)} jersey numbers")
        self.save_configuration()

        return detected_numbers

    def assign_player_name(self, player_id, name, team=None, position=None, jersey_number=None):
        """
        Manually assign a name to a player.

        Args:
            player_id: Player ID
            name: Player name
            team: Team number (1 or 2)
            position: Player position (e.g., "Forward", "Midfielder")
            jersey_number: Jersey number
        """
        self.player_names[player_id] = name

        if position:
            self.player_positions[player_id] = position

        if jersey_number:
            self.jersey_numbers[player_id] = jersey_number

        if team and jersey_number:
            if team not in self.team_rosters:
                self.team_rosters[team] = {}
            self.team_rosters[team][str(jersey_number)] = name

        print(f"Assigned Player {player_id}: {name}" +
              (f" (#{jersey_number})" if jersey_number else "") +
              (f" - {position}" if position else ""))

        self.save_configuration()

    def get_player_label(self, player_id, include_number=True, include_position=False):
        """
        Get a formatted label for a player.

        Args:
            player_id: Player ID
            include_number: Include jersey number if available
            include_position: Include position if available

        Returns:
            str: Formatted player label
        """
        label_parts = []

        # Name or ID
        if player_id in self.player_names:
            label_parts.append(self.player_names[player_id])
        else:
            label_parts.append(f"Player {player_id}")

        # Jersey number
        if include_number and player_id in self.jersey_numbers:
            label_parts.append(f"#{self.jersey_numbers[player_id]}")

        # Position
        if include_position and player_id in self.player_positions:
            label_parts.append(f"({self.player_positions[player_id]})")

        return " ".join(label_parts)

    def create_interactive_labeling_session(self, tracks):
        """
        Create an interactive labeling session for manual player identification.

        Args:
            tracks: Player tracking data

        Returns:
            dict: Updated player mappings
        """
        print("\n" + "="*70)
        print("INTERACTIVE PLAYER LABELING SESSION")
        print("="*70)
        print("\nInstructions:")
        print("  - Enter player information for each detected player")
        print("  - Press Enter to skip a field")
        print("  - Type 'done' to finish labeling")
        print("="*70 + "\n")

        # Get unique player IDs
        unique_players = set()
        for frame_players in tracks['players']:
            unique_players.update(frame_players.keys())

        unique_players = sorted(unique_players)

        for player_id in unique_players:
            print(f"\n--- Player ID: {player_id} ---")

            # Show current info if available
            if player_id in self.player_names:
                print(f"Current name: {self.player_names[player_id]}")
            if player_id in self.jersey_numbers:
                print(f"Current jersey: #{self.jersey_numbers[player_id]}")
            if player_id in self.player_positions:
                print(f"Current position: {self.player_positions[player_id]}")

            # Get input
            name = input("Player name (or Enter to skip): ").strip()
            if name.lower() == 'done':
                break

            jersey_input = input("Jersey number (or Enter to skip): ").strip()
            if jersey_input.lower() == 'done':
                break

            position = input("Position (or Enter to skip): ").strip()
            if position.lower() == 'done':
                break

            team_input = input("Team (1 or 2, or Enter to skip): ").strip()
            if team_input.lower() == 'done':
                break

            # Process inputs
            jersey_number = None
            if jersey_input:
                try:
                    jersey_number = int(jersey_input)
                except ValueError:
                    print("Invalid jersey number. Skipping.")

            team = None
            if team_input:
                try:
                    team = int(team_input)
                    if team not in [1, 2]:
                        print("Invalid team. Must be 1 or 2. Skipping.")
                        team = None
                except ValueError:
                    print("Invalid team. Skipping.")

            # Assign
            if name or jersey_number or position:
                self.assign_player_name(
                    player_id,
                    name if name else self.player_names.get(player_id, f"Player {player_id}"),
                    team=team,
                    position=position if position else None,
                    jersey_number=jersey_number
                )

        print("\n" + "="*70)
        print("Labeling session complete!")
        print(f"Labeled {len(self.player_names)} players")
        print("="*70 + "\n")

        return {
            'player_names': self.player_names,
            'jersey_numbers': self.jersey_numbers,
            'player_positions': self.player_positions
        }

    def import_roster_from_csv(self, csv_path, team_number):
        """
        Import team roster from CSV file.

        CSV format: jersey_number,player_name,position
        Example:
            10,Lionel Messi,Forward
            7,Cristiano Ronaldo,Forward
            1,Manuel Neuer,Goalkeeper

        Args:
            csv_path: Path to CSV file
            team_number: Team number (1 or 2)
        """
        try:
            import csv

            roster = {}
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    jersey_num = row['jersey_number']
                    name = row['player_name']
                    position = row.get('position', '')

                    roster[jersey_num] = {
                        'name': name,
                        'position': position
                    }

            self.team_rosters[team_number] = roster
            print(f"Imported {len(roster)} players for Team {team_number}")
            self.save_configuration()

        except Exception as e:
            print(f"Error importing roster: {e}")

    def match_players_to_roster(self, tracks):
        """
        Match detected players to team roster based on jersey numbers.

        Args:
            tracks: Player tracking data with team assignments
        """
        print("\n=== Matching Players to Roster ===")

        matched = 0
        for player_id, jersey_num in self.jersey_numbers.items():
            # Find player's team from tracks
            team = None
            for frame_players in tracks['players']:
                if player_id in frame_players and 'team' in frame_players[player_id]:
                    team = frame_players[player_id]['team']
                    break

            if team and team in self.team_rosters:
                jersey_str = str(jersey_num)
                if jersey_str in self.team_rosters[team]:
                    player_info = self.team_rosters[team][jersey_str]
                    self.player_names[player_id] = player_info['name']
                    if player_info.get('position'):
                        self.player_positions[player_id] = player_info['position']
                    matched += 1
                    print(f"  Matched Player {player_id} (#{jersey_num}) -> {player_info['name']}")

        print(f"Matched {matched} players to roster")
        self.save_configuration()

    def export_player_mapping(self, output_path='output_stats/player_mapping.json'):
        """
        Export player ID to name mapping for use in reports.

        Args:
            output_path: Path to save mapping JSON
        """
        mapping = {}
        for player_id in self.player_names.keys():
            mapping[player_id] = {
                'name': self.player_names.get(player_id, f"Player {player_id}"),
                'jersey_number': self.jersey_numbers.get(player_id),
                'position': self.player_positions.get(player_id),
                'label': self.get_player_label(player_id, include_number=True, include_position=True)
            }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(mapping, f, indent=2)

        print(f"Exported player mapping to {output_path}")
        return output_path
