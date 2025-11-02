"""
Apply Manual ID Mapping

After you've edited bytetrack_id_mapping.json with real player IDs,
this script will apply those mappings to your statistics and regenerate outputs.

Usage:
    1. Edit output_stats/bytetrack_id_mapping.json
    2. Run: python apply_manual_id_mapping.py
"""

import json
import os
import pickle
from collections import defaultdict


def load_manual_mapping():
    """Load the manual ID mapping from JSON"""
    mapping_file = 'output_stats/bytetrack_id_mapping.json'

    if not os.path.exists(mapping_file):
        print(f"❌ Error: {mapping_file} not found!")
        print("   Run main_simple_tracking.py first to generate the mapping file")
        return None

    with open(mapping_file, 'r') as f:
        bytetrack_mapping = json.load(f)

    # Convert to player ID mapping
    # bytetrack_id -> real_player_id
    id_map = {}
    real_to_bytetrack = defaultdict(list)  # real_player_id -> [bytetrack_ids]

    for bytetrack_id, info in bytetrack_mapping.items():
        real_id = info.get('real_player_id')

        if real_id is not None:
            # Convert bytetrack_id to int
            bt_id = int(bytetrack_id)
            id_map[bt_id] = real_id
            real_to_bytetrack[real_id].append(bt_id)

    return id_map, real_to_bytetrack, bytetrack_mapping


def apply_mapping_to_tracks(tracks, id_map):
    """
    Apply ID mapping to track data

    Args:
        tracks: Original tracks with ByteTrack IDs
        id_map: ByteTrack ID -> Real Player ID mapping

    Returns:
        remapped_tracks: Tracks with real player IDs
    """
    print("\n📝 Applying ID mapping to tracks...")

    remapped_tracks = {
        'players': [],
        'referees': tracks.get('referees', []),
        'ball': tracks['ball']
    }

    # Process each frame
    for frame_num, frame_players in enumerate(tracks['players']):
        if frame_num % 500 == 0:
            print(f"  Processing frame {frame_num}/{len(tracks['players'])}")

        remapped_frame = {}

        for bytetrack_id, player_info in frame_players.items():
            # Get real player ID
            real_id = id_map.get(bytetrack_id, bytetrack_id)  # Use original if not mapped

            # Merge if multiple ByteTrack IDs map to same real player
            if real_id in remapped_frame:
                # Keep the detection with higher confidence or more complete data
                # For simplicity, just keep the first one
                continue

            remapped_frame[real_id] = player_info.copy()
            remapped_frame[real_id]['original_bytetrack_id'] = bytetrack_id

        remapped_tracks['players'].append(remapped_frame)

    print(f"  ✓ Remapped {len(tracks['players'])} frames")

    return remapped_tracks


def regenerate_statistics(remapped_tracks, team_ball_control):
    """Regenerate statistics with remapped IDs"""
    print("\n📊 Regenerating statistics with real player IDs...")

    from player_statistics import PlayerStatistics, StatisticsExporter, StatisticsVisualizer, ReportGenerator

    # Create new statistics tracker
    player_statistics = PlayerStatistics(frame_rate=24)

    # Process all frames
    print("Processing player statistics...")
    for frame_num in range(len(remapped_tracks['players'])):
        if frame_num % 500 == 0:
            print(f"  Frame {frame_num}/{len(remapped_tracks['players'])}")
        player_statistics.update_frame(frame_num, remapped_tracks, team_ball_control)

    # Finalize
    print("Finalizing statistics...")
    player_statistics.finalize_statistics()
    all_stats = player_statistics.get_all_stats()

    print(f"  ✓ Statistics for {len(all_stats['players'])} players")

    return all_stats


def main():
    print("="*70)
    print("MANUAL ID MAPPING TOOL")
    print("="*70)

    # Load manual mapping
    print("\n📂 Loading manual ID mapping...")
    result = load_manual_mapping()

    if result is None:
        return

    id_map, real_to_bytetrack, bytetrack_mapping = result

    print(f"  ✓ Loaded mapping for {len(id_map)} ByteTrack IDs")

    # Show mapping summary
    print("\n📋 Manual Mapping Summary:")
    for real_id, bytetrack_ids in sorted(real_to_bytetrack.items()):
        player_name = bytetrack_mapping[str(bytetrack_ids[0])].get('real_player_name', 'Unknown')
        print(f"  Player {real_id} ({player_name}): ByteTrack IDs {bytetrack_ids}")

    if len(id_map) == 0:
        print("\n⚠️  Warning: No manual mappings found!")
        print("   Edit output_stats/bytetrack_id_mapping.json and set:")
        print("     - 'real_player_id': player number (e.g., 1-11)")
        print("     - 'real_player_name': player name (optional)")
        return

    # Load original tracks
    print("\n📂 Loading original track data...")
    stub_path = 'stubs/track_stubs.pkl'

    if not os.path.exists(stub_path):
        print(f"❌ Error: {stub_path} not found!")
        print("   Run main_simple_tracking.py first to generate tracks")
        return

    with open(stub_path, 'rb') as f:
        tracks = pickle.load(f)

    print(f"  ✓ Loaded tracks for {len(tracks['players'])} frames")

    # Apply mapping
    remapped_tracks = apply_mapping_to_tracks(tracks, id_map)

    # Save remapped tracks
    remapped_stub_path = 'stubs/track_stubs_remapped.pkl'
    os.makedirs('stubs', exist_ok=True)
    with open(remapped_stub_path, 'wb') as f:
        pickle.dump(remapped_tracks, f)
    print(f"  ✓ Saved remapped tracks to: {remapped_stub_path}")

    # Load team ball control
    print("\n📂 Loading team ball control data...")
    # We need to recalculate this with remapped IDs
    from player_ball_assigner import PlayerBallAssigner

    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    default_team = -1

    print("Recalculating ball possession...")
    for frame_num, player_track in enumerate(remapped_tracks['players']):
        if frame_num % 500 == 0:
            print(f"  Frame {frame_num}/{len(remapped_tracks['players'])}")

        if frame_num < len(tracks['ball']) and 1 in tracks['ball'][frame_num]:
            ball_bbox = tracks['ball'][frame_num][1]['bbox']
            assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

            if assigned_player != -1 and 'team' in remapped_tracks['players'][frame_num][assigned_player]:
                remapped_tracks['players'][frame_num][assigned_player]['has_ball'] = True
                team_ball_control.append(remapped_tracks['players'][frame_num][assigned_player]['team'])
            else:
                prev_team = team_ball_control[-1] if team_ball_control else default_team
                team_ball_control.append(prev_team)
        else:
            prev_team = team_ball_control[-1] if team_ball_control else default_team
            team_ball_control.append(prev_team)

    import numpy as np
    team_ball_control = np.array(team_ball_control)

    # Regenerate statistics
    all_stats = regenerate_statistics(remapped_tracks, team_ball_control)

    # Export new statistics
    print("\n📤 Exporting statistics with real player IDs...")
    from player_statistics import StatisticsExporter, StatisticsVisualizer, ReportGenerator

    exporter = StatisticsExporter()

    # Export with different filenames
    output_dir = 'output_stats_remapped'
    os.makedirs(output_dir, exist_ok=True)

    # Export JSON
    json_path = os.path.join(output_dir, 'player_statistics.json')
    exporter.export_json(all_stats, json_path)
    print(f"  JSON: {json_path}")

    # Export CSV
    csv_path = os.path.join(output_dir, 'player_statistics.csv')
    exporter.export_csv(all_stats, csv_path)
    print(f"  CSV: {csv_path}")

    # Export text summary
    txt_path = os.path.join(output_dir, 'match_summary.txt')
    exporter.export_text_summary(all_stats, txt_path)
    print(f"  Text: {txt_path}")

    # Generate visualizations
    print("\n📊 Generating visualizations...")
    visualizer = StatisticsVisualizer()

    # Heat maps
    for player_id in all_stats['players'].keys():
        heat_map_path = visualizer.generate_heat_map(
            all_stats['players'][player_id],
            player_id,
            output_dir=os.path.join(output_dir, 'heat_maps')
        )

    # Comparison charts
    visualizer.generate_player_comparison_chart(
        all_stats,
        metric='total_distance_m',
        top_n=10,
        output_dir=os.path.join(output_dir, 'charts')
    )

    # Team comparison
    visualizer.generate_team_comparison(
        all_stats,
        output_dir=os.path.join(output_dir, 'charts')
    )

    # Generate reports
    print("\n📝 Generating HTML reports...")
    report_gen = ReportGenerator()

    for player_id in all_stats['players'].keys():
        report_gen.generate_player_report(
            all_stats['players'][player_id],
            player_id,
            output_dir=os.path.join(output_dir, 'reports')
        )

    report_gen.generate_match_summary_report(
        all_stats,
        output_dir=os.path.join(output_dir, 'reports')
    )

    print("\n" + "="*70)
    print("✅ MANUAL ID MAPPING COMPLETE")
    print("="*70)
    print(f"\n📁 Outputs saved to: {output_dir}/")
    print("\n📊 Statistics now use real player IDs!")
    print("   - Player 1, Player 2, etc. (instead of ByteTrack IDs)")
    print("\n💡 Next steps:")
    print("   1. Check output_stats_remapped/match_summary.txt")
    print("   2. Review player statistics in CSV/JSON files")
    print("   3. View heat maps and charts")
    print("="*70)


if __name__ == "__main__":
    main()
