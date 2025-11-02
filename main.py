
import numpy as np
# Standard library imports
import os

# Third-party imports
import cv2
import numpy as np

# Local imports
from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from player_reid import PlayerReID
from player_statistics import PlayerStatistics, StatisticsVisualizer, StatisticsExporter, ReportGenerator, PlayerIdentifier, AdvancedTacticalAnalyzer


def main():
    # Configuration
    input_path = 'input_videos/EES_Football_part002.mp4'

    # Memory optimization: Skip video output if memory is limited
    # Set to False to skip video rendering and save memory (stats will still be generated)
    GENERATE_OUTPUT_VIDEO = True

    # Check if input video exists
    if not os.path.exists(input_path):
        print(f"Error: Input video file not found at {input_path}")
        print("Please ensure the video file exists in the input_videos folder")
        return
        
    # Read Video
    # For full matches: limit frames to avoid memory issues
    # 3600 frames = 2.5 minutes at 24fps (reduced for memory optimization)
    # 7200 frames = 5 minutes, 14400 = 10 minutes
    # Adjust max_frames based on your system's available memory
    print(f"Reading video from {input_path}...")
    video_frames = read_video(input_path, max_frames=3600)
    
    if not video_frames or len(video_frames) == 0:
        print("Error: Could not read any frames from the video file")
        print("Please check if the video file is valid and not corrupted")
        return
        
    print(f"Successfully read {len(video_frames)} frames")

    # Initialize Tracker
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=False,
                                       stub_path='stubs/track_stubs.pkl')
    # Get object positions
    tracker.add_position_to_tracks(tracks)

    # camera movement estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames,
                                                                                read_from_stub=False,
                                                                                stub_path='stubs/camera_movement_stub.pkl')
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks,camera_movement_per_frame)


    # View Transformer with field detection, adaptive zoom, and player height fallback
    view_transformer = ViewTransformer(use_field_detection=True, adaptive_zoom=True, use_player_height_fallback=True)

    # Try to load calibrated homography
    import pickle
    homography_available = False
    if os.path.exists('field_homography.pkl'):
        with open('field_homography.pkl', 'rb') as f:
            calibration_data = pickle.load(f)

            # Handle both old format (just H matrix) and new format (dict with metadata)
            if isinstance(calibration_data, dict):
                H = calibration_data['homography']
                ref_type = calibration_data.get('reference_type', 'unknown')
                ref_name = calibration_data.get('reference_name', 'Unknown')
                print(f"Loaded calibrated homography from field_homography.pkl")
                print(f"Reference used: {ref_name} ({ref_type})")
            else:
                # Old format: just the homography matrix
                H = calibration_data
                print("Loaded calibrated homography from field_homography.pkl (legacy format)")

            view_transformer.set_homography_matrix(H)

            # Setup adaptive homography for videos with zoom
            print("Setting up adaptive homography for camera zoom...")
            view_transformer.setup_adaptive_homography(H, video_frames)
            homography_available = True
    else:
        # Use automatic estimation (less accurate)
        view_transformer.estimate_homography_from_frame(video_frames[0])
        print("Using automatic homography estimation")
        print("For better accuracy, run: python calibrate_field.py input_videos/trial.mp4")

    # Setup player height calibration as fallback for when field features disappear
    avg_player_height = 1.8
    calibration_interval = 20
    print("\nSetting up player height calibration (fallback for zoom/occlusion)...")
    print(f"Assuming average player height: {avg_player_height}m")
    print(f"Calibration interval: every {calibration_interval} frames")
    view_transformer.setup_player_height_calibration(tracks, avg_height=avg_player_height, interval=calibration_interval)

    view_transformer.add_transformed_position_to_tracks(tracks)

    # Interpolate Ball Positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Assign Player Teams (Enhanced with temporal consistency)
    print("\n=== Team Assignment (Enhanced with Temporal Voting) ===")
    print("Configuration:")
    print("  - Temporal consistency: Enabled")
    print("  - Voting window: 10 frames")
    print("  - Enhanced color extraction: Enabled (removes skin/field)")
    print("  - Multi-frame sampling: Enabled (uses first 50 frames)")

    team_assigner = TeamAssigner(use_temporal_consistency=True, voting_window=10)

    # Use multi-frame team assignment for better accuracy
    print("\nAnalyzing player colors across multiple frames...")
    success = team_assigner.assign_team_color_multi_frame(
        video_frames,
        tracks['players'],
        max_frames=50
    )

    if not success:
        print("\n⚠️  Warning: Team color assignment failed!")
        print("   Attempting fallback: single frame assignment...")
        # Fallback to single frame if multi-frame fails
        success = team_assigner.assign_team_color(video_frames[0], tracks['players'][0])

        if not success:
            print("   ✗ Fallback also failed. All players will have team = -1")
            print("   This may happen if:")
            print("     - Not enough players detected")
            print("     - Player bounding boxes are too small")
            print("     - Teams have very similar colors")
        else:
            print("   ✓ Fallback succeeded")

    print("Assigning teams to players...")
    for frame_num, player_track in enumerate(tracks['players']):
        if frame_num % 500 == 0:
            print(f"  Processing frame {frame_num}/{len(tracks['players'])}")

        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team
            # Assign team color only if clustering produced team colors
            if team in team_assigner.team_colors:
                tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]
            else:
                tracks['players'][frame_num][player_id]['team_color'] = None

    # Print team assignment statistics
    team_stats = team_assigner.get_statistics()
    print("\nTeam Assignment Statistics:")
    print(f"  Total players: {team_stats['total_players']}")
    print(f"  Team 1: {team_stats['team_1_count']} players")
    print(f"  Team 2: {team_stats['team_2_count']} players")
    if team_stats['unknown_count'] > 0:
        print(f"  Unknown: {team_stats['unknown_count']} players")
    if 'avg_confidence' in team_stats and team_stats['avg_confidence'] > 0:
        print(f"  Average confidence: {team_stats['avg_confidence']:.1%}")
        print(f"  High confidence (>80%): {team_stats.get('confident_players', 0)} players")

    # Player Re-Identification (consistent IDs across frames)
    print("\n=== Player Re-Identification (Enhanced with Temporal Smoothing) ===")
    print("Configuration:")
    print("  - Similarity threshold: 0.45 (more lenient for stability)")
    print("  - Team filtering: Enabled")
    print("  - Temporal smoothing: Enabled (voting window = 7 frames)")
    print("  - Position continuity: Enabled")

    player_reid = PlayerReID(
        similarity_threshold=0.35,      # MODERATE: Much lower for maximum stability
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )
    tracks = player_reid.process_tracks(video_frames, tracks)

    # Export Re-ID mapping for analysis
    if not os.path.exists('output_stats'):
        os.makedirs('output_stats')
    player_reid.export_reid_mapping('output_stats/reid_mapping.json')

    # Assign Ball Aquisition
    player_assigner =PlayerBallAssigner()
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    default_team = -1
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1 and 'team' in tracks['players'][frame_num][assigned_player]:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            # Use previous team if available, otherwise use default
            prev_team = team_ball_control[-1] if team_ball_control else default_team
            team_ball_control.append(prev_team)

    team_ball_control = np.array(team_ball_control)

    # Player Statistics Tracking (Phase 1: Basic Statistics)
    print("\n=== Player Statistics Tracking ===")
    player_statistics = PlayerStatistics(frame_rate=24)

    # Process all frames
    print("Processing player statistics...")
    for frame_num in range(len(tracks['players'])):
        player_statistics.update_frame(frame_num, tracks, team_ball_control)

    # Finalize statistics
    print("Finalizing statistics...")
    player_statistics.finalize_statistics()
    all_stats = player_statistics.get_all_stats()

    print(f"Total players tracked: {len(all_stats['players'])}")
    print(f"Team 1 players: {len(all_stats['match_info']['teams'][1])}")
    print(f"Team 2 players: {len(all_stats['match_info']['teams'][2])}")

    # Export statistics to all formats (Phase 4)
    print("\n=== Exporting Statistics ===")
    exporter = StatisticsExporter()
    export_paths = exporter.export_all_formats(all_stats)
    for format_type, path in export_paths.items():
        print(f"  {format_type.upper()}: {path}")

    # Generate visualizations (Phase 4)
    print("\n=== Generating Visualizations ===")
    visualizer = StatisticsVisualizer()

    # Generate heat maps for all players
    print("Generating heat maps...")
    for player_id in all_stats['players'].keys():
        heat_map_path = visualizer.generate_heat_map(
            all_stats['players'][player_id],
            player_id
        )
        if heat_map_path:
            print(f"  Heat map: {heat_map_path}")

    # Generate speed distribution charts for all players
    print("Generating speed distribution charts...")
    for player_id in all_stats['players'].keys():
        chart_path = visualizer.generate_speed_distribution_chart(
            all_stats['players'][player_id],
            player_id
        )
        if chart_path:
            print(f"  Speed chart: {chart_path}")

    # Generate comparison charts
    print("Generating comparison charts...")
    comparison_metrics = ['total_distance_m', 'top_speed_kmh', 'pass_accuracy_pct', 'sprint_count']
    for metric in comparison_metrics:
        comp_path = visualizer.generate_player_comparison_chart(all_stats, metric=metric, top_n=10)
        if comp_path:
            print(f"  Comparison ({metric}): {comp_path}")

    # Generate team comparison
    team_comp_path = visualizer.generate_team_comparison(all_stats)
    if team_comp_path:
        print(f"  Team comparison: {team_comp_path}")

    # Generate HTML reports (Phase 4)
    print("\n=== Generating HTML Reports ===")
    report_gen = ReportGenerator()

    # Generate individual player reports
    print("Generating player reports...")
    for player_id in all_stats['players'].keys():
        report_path = report_gen.generate_player_report(
            all_stats['players'][player_id],
            player_id
        )
        if report_path:
            print(f"  Player {player_id} report: {report_path}")

    # Generate match summary report
    match_report_path = report_gen.generate_match_summary_report(all_stats)
    if match_report_path:
        print(f"  Match summary: {match_report_path}")

    print("\n=== Statistics Analysis Complete ===")
    print(f"All outputs saved to: output_stats/")
    print(f"  - JSON, CSV, and text exports")
    print(f"  - Heat maps and charts in heat_maps/ and charts/")
    print(f"  - HTML reports in reports/")

    # Phase 6: Advanced Features (Player Identification & Tactical Analysis)
    print("\n=== Phase 6: Advanced Features ===" )

    # Player Identification (Manual labeling system)
    print("\n--- Player Identification ---")
    player_identifier = PlayerIdentifier(config_path='player_config.json', enable_ocr=False)

    # Export player mapping for reference
    player_mapping_path = player_identifier.export_player_mapping('output_stats/player_mapping.json')
    print(f"  Player mapping: {player_mapping_path}")
    print(f"  Note: Use player_identifier.assign_player_name() to manually label players")
    print(f"  Or run player_identifier.create_interactive_labeling_session(tracks) for interactive labeling")

    # Advanced Tactical Analysis
    print("\n--- Advanced Tactical Analysis ---")
    tactical_analyzer = AdvancedTacticalAnalyzer()

    # Analyze formations and tactical patterns (sample every 20 frames for performance)
    print("Analyzing formations and team shapes...")
    sample_interval = 20
    previous_ball_pos = None
    previous_team_positions = {1: [], 2: []}

    for frame_num in range(0, len(tracks['players']), sample_interval):
        frame_players = tracks['players'][frame_num]

        # Get team positions
        team1_positions = []
        team2_positions = []

        for player_id, player_data in frame_players.items():
            if 'position_transformed' in player_data and 'team' in player_data:
                pos = player_data['position_transformed']
                team = player_data['team']

                if team == 1:
                    team1_positions.append(pos)
                elif team == 2:
                    team2_positions.append(pos)

        # Formation detection
        if len(team1_positions) >= 8:
            tactical_analyzer.detect_formation(team1_positions, team=1, frame_num=frame_num)

        if len(team2_positions) >= 8:
            tactical_analyzer.detect_formation(team2_positions, team=2, frame_num=frame_num)

        # Team shape analysis
        if len(team1_positions) >= 2:
            tactical_analyzer.analyze_team_shape(team1_positions, team=1, frame_num=frame_num)

        if len(team2_positions) >= 2:
            tactical_analyzer.analyze_team_shape(team2_positions, team=2, frame_num=frame_num)

        # Get ball position
        if frame_num < len(tracks['ball']):
            ball_data = tracks['ball'][frame_num]
            if 1 in ball_data and 'position_transformed' in ball_data[1]:
                ball_pos = ball_data[1]['position_transformed']

                # Pressing detection
                ball_possessing_team = team_ball_control[frame_num] if frame_num < len(team_ball_control) else -1

                if ball_possessing_team == 1 and len(team2_positions) >= 3:
                    # Team 2 is defending
                    tactical_analyzer.detect_pressing_trigger(
                        frame_num, ball_pos, team2_positions, team1_positions,
                        team=2, previous_ball_position=previous_ball_pos
                    )
                elif ball_possessing_team == 2 and len(team1_positions) >= 3:
                    # Team 1 is defending
                    tactical_analyzer.detect_pressing_trigger(
                        frame_num, ball_pos, team1_positions, team2_positions,
                        team=1, previous_ball_position=previous_ball_pos
                    )

                previous_ball_pos = ball_pos

        previous_team_positions[1] = team1_positions
        previous_team_positions[2] = team2_positions

    # Get tactical summaries
    print("\n--- Tactical Summary ---")
    team1_tactical = tactical_analyzer.get_tactical_summary(1)
    team2_tactical = tactical_analyzer.get_tactical_summary(2)

    print(f"\nTeam 1:")
    print(f"  Most common formation: {team1_tactical['formations']['most_common']}")
    print(f"  Formation changes: {team1_tactical['formations']['formation_changes']}")
    print(f"  Avg team depth: {team1_tactical['team_shape']['avg_depth_m']:.1f}m")
    print(f"  Avg team width: {team1_tactical['team_shape']['avg_width_m']:.1f}m")
    print(f"  Team shape: {team1_tactical['team_shape']['most_common_shape']}")
    print(f"  Pressing events: {team1_tactical['pressing']['total_pressing_events']}")

    print(f"\nTeam 2:")
    print(f"  Most common formation: {team2_tactical['formations']['most_common']}")
    print(f"  Formation changes: {team2_tactical['formations']['formation_changes']}")
    print(f"  Avg team depth: {team2_tactical['team_shape']['avg_depth_m']:.1f}m")
    print(f"  Avg team width: {team2_tactical['team_shape']['avg_width_m']:.1f}m")
    print(f"  Team shape: {team2_tactical['team_shape']['most_common_shape']}")
    print(f"  Pressing events: {team2_tactical['pressing']['total_pressing_events']}")

    # Export tactical analysis
    tactical_export_path = tactical_analyzer.export_tactical_analysis('output_stats/tactical_analysis.json')
    print(f"\n  Tactical analysis: {tactical_export_path}")

    print("\n=== Phase 6: Advanced Features Complete ===")
    print(f"  - Player identification system ready")
    print(f"  - Formation detection: {team1_tactical['formations']['most_common']} vs {team2_tactical['formations']['most_common']}")
    print(f"  - Tactical analysis exported")

    # Video rendering (optional - can be disabled to save memory)
    if GENERATE_OUTPUT_VIDEO:
        # Memory cleanup before video rendering
        print("\n=== Preparing Video Output ===")
        print("Cleaning up memory before video rendering...")

        # Clear large data structures that are no longer needed
        import gc

        # Clear player statistics internal data (keep only exported data)
        player_statistics = None
        all_stats = None

        # Clear visualizer and exporter objects
        visualizer = None
        exporter = None
        report_gen = None

        # Clear tactical analyzer internal data
        tactical_analyzer = None
        team1_tactical = None
        team2_tactical = None

        # Clear player identifier
        player_identifier = None

        # Force garbage collection
        gc.collect()

        print("Memory cleanup complete. Starting video rendering...")

        try:
            # Draw output
            ## Draw object Tracks
            output_video_frames = tracker.draw_annotations(video_frames, tracks,team_ball_control)

            ## Draw Camera movement
            output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames,camera_movement_per_frame)

            ## Draw Speed and Distance
            speed_and_distance_estimator.draw_speed_and_distance(output_video_frames,tracks)

            # Save video
            save_video(output_video_frames, 'output_videos/output_video.avi')

            print("\n=== Video Output Complete ===")
            print("Output video saved to: output_videos/output_video.avi")

        except MemoryError as e:
            print("\n=== Memory Error During Video Rendering ===")
            print(f"Error: {e}")
            print("\nThe system ran out of memory while rendering the video.")
            print("To fix this issue, you have several options:")
            print("  1. Set GENERATE_OUTPUT_VIDEO = False in main.py to skip video rendering")
            print("  2. Process fewer frames by reducing max_frames in read_video() (currently 7200)")
            print("  3. Close other applications to free up memory")
            print("  4. Increase system RAM")
            print("\nNote: All statistics have been successfully generated and exported.")
            print("You can view the analysis in the output_stats/ directory.")

    else:
        print("\n=== Video Output Skipped ===")
        print("Video rendering disabled (GENERATE_OUTPUT_VIDEO = False)")
        print("To enable video output, set GENERATE_OUTPUT_VIDEO = True in main.py")

if __name__ == '__main__':
    main()

    