"""
Diagnostic script to identify why team assignment is failing.
"""

import cv2
import numpy as np
from utils import read_video
from trackers import Tracker
from team_assigner import TeamAssigner

def diagnose_team_assignment():
    print("="*70)
    print("TEAM ASSIGNMENT DIAGNOSTIC")
    print("="*70)

    # Read first few frames
    input_path = 'input_videos/EES_Football_part002.mp4'
    print(f"\n1. Reading video: {input_path}")
    video_frames = read_video(input_path, max_frames=100)
    print(f"   ✓ Read {len(video_frames)} frames")

    # Initialize tracker
    print("\n2. Initializing tracker...")
    tracker = Tracker('models/best.pt')
    print(f"   ✓ Model loaded")
    print(f"   Model classes: {tracker.model.names}")

    # Get tracks for first 100 frames
    print("\n3. Getting player tracks...")
    tracks = tracker.get_object_tracks(video_frames, read_from_stub=False, stub_path=None)
    print(f"   ✓ Got tracks for {len(tracks['players'])} frames")

    # Check first frame
    print("\n4. Checking first frame (frame 0):")
    first_frame_players = tracks['players'][0]
    print(f"   Players detected in frame 0: {len(first_frame_players)}")

    if len(first_frame_players) == 0:
        print("   ✗ ISSUE: No players detected in first frame!")
        print("   Checking next few frames...")

        for i in range(min(20, len(tracks['players']))):
            if len(tracks['players'][i]) > 0:
                print(f"   First frame with players: frame {i} ({len(tracks['players'][i])} players)")
                first_frame_with_players = i
                break
        else:
            print("   ✗ CRITICAL: No players detected in first 20 frames!")
            return
    else:
        print(f"   ✓ Found {len(first_frame_players)} players in first frame")
        first_frame_with_players = 0

    # Test team color assignment
    print(f"\n5. Testing team color assignment on frame {first_frame_with_players}:")
    team_assigner = TeamAssigner(use_temporal_consistency=True, voting_window=10)

    test_frame = video_frames[first_frame_with_players]
    test_players = tracks['players'][first_frame_with_players]

    print(f"   Players to analyze: {len(test_players)}")

    # Try to assign team colors
    result = team_assigner.assign_team_color(test_frame, test_players)

    print(f"\n6. Team assignment results:")
    if hasattr(team_assigner, 'kmeans') and team_assigner.kmeans is not None:
        print(f"   ✓ KMeans model created successfully")
        print(f"   Team 1 color (BGR): {team_assigner.team_colors.get(1)}")
        print(f"   Team 2 color (BGR): {team_assigner.team_colors.get(2)}")
    else:
        print(f"   ✗ ISSUE: KMeans model not created!")
        print(f"   This means not enough valid player colors were extracted.")

    # Test individual player color extraction
    print(f"\n7. Testing player color extraction:")
    for idx, (player_id, player_data) in enumerate(list(test_players.items())[:5]):
        bbox = player_data['bbox']
        color = team_assigner.get_player_color(test_frame, bbox, enhanced=True)

        if color is not None:
            print(f"   Player {player_id}: Color = {color} (BGR)")
        else:
            print(f"   Player {player_id}: ✗ Failed to extract color")

        if idx >= 4:  # Only show first 5
            break

    # Test actual team assignment
    if hasattr(team_assigner, 'kmeans') and team_assigner.kmeans is not None:
        print(f"\n8. Testing get_player_team:")
        for idx, (player_id, player_data) in enumerate(list(test_players.items())[:5]):
            bbox = player_data['bbox']
            team = team_assigner.get_player_team(test_frame, bbox, player_id)
            print(f"   Player {player_id}: Team = {team}")

            if idx >= 4:
                break

    print("\n" + "="*70)
    print("DIAGNOSIS COMPLETE")
    print("="*70)

    print("\n📊 Summary:")
    if not hasattr(team_assigner, 'kmeans') or team_assigner.kmeans is None:
        print("❌ PROBLEM IDENTIFIED:")
        print("   - KMeans clustering failed during team color assignment")
        print("   - This causes all players to get team = -1")
        print("\n💡 Possible causes:")
        print("   1. Not enough players detected in first frame")
        print("   2. Player colors not extracting properly (bboxes too small/invalid)")
        print("   3. All players have similar colors (can't separate into 2 teams)")
        print("   4. Enhanced color extraction removing too much (try enhanced=False)")
        print("\n🔧 Suggested fixes:")
        print("   1. Use multiple frames for initial team assignment (not just frame 0)")
        print("   2. Add more robust color extraction")
        print("   3. Fallback to simpler color extraction if enhanced fails")
    else:
        print("✅ Team assignment working correctly!")

if __name__ == "__main__":
    diagnose_team_assignment()
