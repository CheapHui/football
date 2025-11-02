import json
import csv
import os
from datetime import datetime

class StatisticsExporter:
    """
    Exports player statistics to various formats (JSON, CSV, Excel).
    """

    def __init__(self, output_dir='output_stats'):
        """
        Args:
            output_dir: Directory to save export files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def export_to_json(self, all_stats, filename='player_statistics.json'):
        """
        Export statistics to JSON format.

        Args:
            all_stats: All statistics dictionary
            filename: Output filename

        Returns:
            str: Path to saved JSON file
        """
        filepath = os.path.join(self.output_dir, filename)

        # Convert numpy types to native Python types
        def convert_numpy(obj):
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                # Convert both keys and values to handle numpy types in dictionary keys
                return {convert_numpy(k): convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_numpy(item) for item in obj)
            else:
                return obj

        # Add metadata
        export_data = {
            'export_info': {
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'version': '1.0'
            },
            'statistics': convert_numpy(all_stats)
        }

        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)

        return filepath

    def export_to_csv(self, all_stats, filename='player_statistics.csv'):
        """
        Export player statistics to CSV format.

        Args:
            all_stats: All statistics dictionary
            filename: Output filename

        Returns:
            str: Path to saved CSV file
        """
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Header
            header = [
                'Player ID', 'Team',
                # Movement
                'Total Distance (m)', 'Avg Speed (km/h)', 'Top Speed (km/h)',
                'Sprint Count', 'Sprint Distance (m)',
                'Acceleration Count', 'Deceleration Count',
                'Walking %', 'Jogging %', 'Running %', 'Sprinting %',
                # Ball Interaction
                'Ball Touches', 'Possession Time (s)', 'Possession %',
                'Dribble Distance (m)', 'Avg Possession Duration (s)',
                # Passing
                'Passes Attempted', 'Passes Completed', 'Passes Intercepted',
                'Pass Accuracy %', 'Avg Pass Distance (m)',
                'Short Passes', 'Medium Passes', 'Long Passes',
                'Forward Passes', 'Backward Passes', 'Lateral Passes',
                # Shots
                'Total Shots', 'Avg Shot Distance (m)',
                # Positional
                'Avg Position X', 'Avg Position Y', 'Position Variance',
                'Defensive Third %', 'Middle Third %', 'Attacking Third %',
                'Field Coverage %',
                # Tactical
                'Defensive Actions', 'Pressing Intensity/min',
                'Off-Ball Runs', 'Forward Runs', 'Defensive Recoveries',
                'Avg Teammate Distance (m)'
            ]
            writer.writerow(header)

            # Data rows
            for player_id, stats in all_stats['players'].items():
                row = [
                    player_id,
                    stats.get('team', ''),
                    # Movement
                    stats['movement']['total_distance_m'],
                    stats['movement']['avg_speed_kmh'],
                    stats['movement']['top_speed_kmh'],
                    stats['movement']['sprint_count'],
                    stats['movement']['sprint_distance_m'],
                    stats['movement']['acceleration_count'],
                    stats['movement']['deceleration_count'],
                    stats['movement']['time_distribution']['walking'],
                    stats['movement']['time_distribution']['jogging'],
                    stats['movement']['time_distribution']['running'],
                    stats['movement']['time_distribution']['sprinting'],
                    # Ball Interaction
                    stats['ball_interaction']['touches'],
                    stats['ball_interaction']['possession_time_sec'],
                    stats['ball_interaction']['possession_percentage'],
                    stats['ball_interaction']['dribble_distance_m'],
                    stats['ball_interaction']['avg_possession_duration_sec'],
                    # Passing
                    stats['passing']['passes_attempted'],
                    stats['passing']['passes_completed'],
                    stats['passing']['passes_intercepted'],
                    stats['passing']['pass_accuracy_pct'],
                    stats['passing']['avg_pass_distance_m'],
                    stats['passing']['pass_distance_breakdown']['short_passes'],
                    stats['passing']['pass_distance_breakdown']['medium_passes'],
                    stats['passing']['pass_distance_breakdown']['long_passes'],
                    stats['passing']['pass_direction_breakdown']['forward_passes'],
                    stats['passing']['pass_direction_breakdown']['backward_passes'],
                    stats['passing']['pass_direction_breakdown']['lateral_passes'],
                    # Shots
                    stats['shots']['shots_total'],
                    stats['shots']['avg_shot_distance_m'],
                    # Positional
                    stats['positional_advanced']['avg_position']['x'],
                    stats['positional_advanced']['avg_position']['y'],
                    stats['positional_advanced']['position_variance'],
                    stats['positional_advanced']['zone_distribution']['defensive_third_pct'],
                    stats['positional_advanced']['zone_distribution']['middle_third_pct'],
                    stats['positional_advanced']['zone_distribution']['attacking_third_pct'],
                    stats['positional_advanced']['field_coverage_pct'],
                    # Tactical
                    stats['tactical']['defensive_actions'],
                    stats['tactical']['pressing_intensity_per_min'],
                    stats['tactical']['off_ball_runs'],
                    stats['tactical']['forward_runs'],
                    stats['tactical']['defensive_recoveries'],
                    stats['tactical']['avg_teammate_distance_m']
                ]
                writer.writerow(row)

        return filepath

    def export_team_summary_csv(self, all_stats, filename='team_summary.csv'):
        """
        Export team summary to CSV format.

        Args:
            all_stats: All statistics dictionary
            filename: Output filename

        Returns:
            str: Path to saved CSV file
        """
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Header
            header = [
                'Team', 'Player Count', 'Total Distance (m)',
                'Avg Distance per Player (m)', 'Total Sprints',
                'Total Ball Touches', 'Avg Touches per Player'
            ]
            writer.writerow(header)

            # Data rows
            for team_id in [1, 2]:
                team_stats = all_stats['teams'].get(team_id)
                if team_stats:
                    row = [
                        f"Team {team_id}",
                        team_stats['player_count'],
                        team_stats['total_distance_m'],
                        team_stats['avg_distance_per_player_m'],
                        team_stats['total_sprints'],
                        team_stats['total_ball_touches'],
                        team_stats['avg_touches_per_player']
                    ]
                    writer.writerow(row)

        return filepath

    def export_match_summary(self, all_stats, filename='match_summary.txt'):
        """
        Export match summary to text format.

        Args:
            all_stats: All statistics dictionary
            filename: Output filename

        Returns:
            str: Path to saved text file
        """
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("MATCH STATISTICS SUMMARY\n")
            f.write("=" * 70 + "\n\n")

            # Match Info
            match_info = all_stats['match_info']
            f.write("MATCH INFORMATION\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total Frames: {match_info['total_frames']}\n")
            f.write(f"Duration: {match_info['duration_seconds']:.1f} seconds "
                   f"({match_info['duration_seconds']/60:.1f} minutes)\n")
            f.write(f"Team 1 Players: {len(match_info['teams'][1])}\n")
            f.write(f"Team 2 Players: {len(match_info['teams'][2])}\n\n")

            # Team Statistics
            for team_id in [1, 2]:
                team_stats = all_stats['teams'].get(team_id)
                if team_stats:
                    f.write(f"\nTEAM {team_id} SUMMARY\n")
                    f.write("-" * 70 + "\n")
                    f.write(f"Players: {team_stats['player_count']}\n")
                    f.write(f"Total Distance: {team_stats['total_distance_m']:.1f} m\n")
                    f.write(f"Avg Distance per Player: {team_stats['avg_distance_per_player_m']:.1f} m\n")
                    f.write(f"Total Sprints: {team_stats['total_sprints']}\n")
                    f.write(f"Total Ball Touches: {team_stats['total_ball_touches']}\n")
                    f.write(f"Avg Touches per Player: {team_stats['avg_touches_per_player']:.1f}\n")

            # Top Performers
            f.write("\n\nTOP PERFORMERS\n")
            f.write("-" * 70 + "\n")

            # Most Distance
            max_distance_player = max(all_stats['players'].items(),
                                     key=lambda x: x[1]['movement']['total_distance_m'])
            f.write(f"\nMost Distance Covered:\n")
            f.write(f"  Player {max_distance_player[0]}: "
                   f"{max_distance_player[1]['movement']['total_distance_m']:.1f} m\n")

            # Fastest Speed
            max_speed_player = max(all_stats['players'].items(),
                                  key=lambda x: x[1]['movement']['top_speed_kmh'])
            f.write(f"\nFastest Speed:\n")
            f.write(f"  Player {max_speed_player[0]}: "
                   f"{max_speed_player[1]['movement']['top_speed_kmh']:.1f} km/h\n")

            # Most Passes
            max_passes_player = max(all_stats['players'].items(),
                                   key=lambda x: x[1]['passing']['passes_attempted'])
            f.write(f"\nMost Passes:\n")
            f.write(f"  Player {max_passes_player[0]}: "
                   f"{max_passes_player[1]['passing']['passes_attempted']} attempts\n")

            # Best Pass Accuracy (min 5 passes)
            accurate_passers = [(pid, stats) for pid, stats in all_stats['players'].items()
                               if stats['passing']['passes_attempted'] >= 5]
            if accurate_passers:
                max_accuracy_player = max(accurate_passers,
                                         key=lambda x: x[1]['passing']['pass_accuracy_pct'])
                f.write(f"\nBest Pass Accuracy (min 5 passes):\n")
                f.write(f"  Player {max_accuracy_player[0]}: "
                       f"{max_accuracy_player[1]['passing']['pass_accuracy_pct']:.1f}%\n")

            f.write("\n" + "=" * 70 + "\n")

        return filepath

    def export_all_formats(self, all_stats):
        """
        Export statistics to all formats.

        Args:
            all_stats: All statistics dictionary

        Returns:
            dict: Paths to all exported files
        """
        return {
            'json': self.export_to_json(all_stats),
            'csv': self.export_to_csv(all_stats),
            'team_csv': self.export_team_summary_csv(all_stats),
            'summary': self.export_match_summary(all_stats)
        }
