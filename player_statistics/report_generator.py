import os
from datetime import datetime

class ReportGenerator:
    """
    Generates HTML reports for player and team statistics.
    HTML can be opened in browser or converted to PDF.
    """

    def __init__(self, output_dir='output_stats'):
        """
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = output_dir
        self.reports_dir = os.path.join(output_dir, 'reports')
        os.makedirs(self.reports_dir, exist_ok=True)

    def generate_player_report(self, player_stats, player_id, visualizations=None):
        """
        Generate individual player performance report in HTML.

        Args:
            player_stats: Player statistics dictionary
            player_id: Player ID
            visualizations: Dictionary of visualization paths

        Returns:
            str: Path to saved HTML report
        """
        filepath = os.path.join(self.reports_dir, f'player_{player_id}_report.html')

        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Player {player_id} Performance Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        .section {{
            margin: 20px 0;
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .stat-card.green {{
            background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        }}
        .stat-card.orange {{
            background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        }}
        .stat-card.blue {{
            background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);
        }}
        .stat-label {{
            font-size: 14px;
            opacity: 0.9;
            margin-bottom: 5px;
        }}
        .stat-value {{
            font-size: 28px;
            font-weight: bold;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .visualization {{
            margin: 20px 0;
            text-align: center;
        }}
        .visualization img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
        .footer {{
            margin-top: 40px;
            text-align: center;
            color: #7f8c8d;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Player {player_id} Performance Report</h1>
        <p><strong>Team:</strong> Team {player_stats.get('team', 'Unknown')}</p>
        <p><strong>Report Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>Key Highlights</h2>
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-label">Total Distance</div>
                <div class="stat-value">{player_stats['movement']['total_distance_m']:.1f} m</div>
            </div>
            <div class="stat-card green">
                <div class="stat-label">Top Speed</div>
                <div class="stat-value">{player_stats['movement']['top_speed_kmh']:.1f} km/h</div>
            </div>
            <div class="stat-card orange">
                <div class="stat-label">Sprints</div>
                <div class="stat-value">{player_stats['movement']['sprint_count']}</div>
            </div>
            <div class="stat-card blue">
                <div class="stat-label">Pass Accuracy</div>
                <div class="stat-value">{player_stats['passing']['pass_accuracy_pct']:.1f}%</div>
            </div>
        </div>

        <h2>Movement Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Total Distance Covered</td>
                <td>{player_stats['movement']['total_distance_m']:.2f} m</td>
            </tr>
            <tr>
                <td>Average Speed</td>
                <td>{player_stats['movement']['avg_speed_kmh']:.2f} km/h</td>
            </tr>
            <tr>
                <td>Top Speed</td>
                <td>{player_stats['movement']['top_speed_kmh']:.2f} km/h</td>
            </tr>
            <tr>
                <td>Sprint Count</td>
                <td>{player_stats['movement']['sprint_count']}</td>
            </tr>
            <tr>
                <td>Sprint Distance</td>
                <td>{player_stats['movement']['sprint_distance_m']:.2f} m</td>
            </tr>
            <tr>
                <td>Accelerations</td>
                <td>{player_stats['movement']['acceleration_count']}</td>
            </tr>
            <tr>
                <td>Decelerations</td>
                <td>{player_stats['movement']['deceleration_count']}</td>
            </tr>
        </table>

        <h3>Speed Distribution</h3>
        <table>
            <tr>
                <th>Speed Category</th>
                <th>Time %</th>
            </tr>
            <tr>
                <td>Walking (&lt;7 km/h)</td>
                <td>{player_stats['movement']['time_distribution']['walking']:.1f}%</td>
            </tr>
            <tr>
                <td>Jogging (7-15 km/h)</td>
                <td>{player_stats['movement']['time_distribution']['jogging']:.1f}%</td>
            </tr>
            <tr>
                <td>Running (15-20 km/h)</td>
                <td>{player_stats['movement']['time_distribution']['running']:.1f}%</td>
            </tr>
            <tr>
                <td>Sprinting (&gt;24 km/h)</td>
                <td>{player_stats['movement']['time_distribution']['sprinting']:.1f}%</td>
            </tr>
        </table>

        <h2>Ball Interaction & Passing</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Ball Touches</td>
                <td>{player_stats['ball_interaction']['touches']}</td>
            </tr>
            <tr>
                <td>Possession Time</td>
                <td>{player_stats['ball_interaction']['possession_time_sec']:.2f} seconds</td>
            </tr>
            <tr>
                <td>Dribble Distance</td>
                <td>{player_stats['ball_interaction']['dribble_distance_m']:.2f} m</td>
            </tr>
            <tr>
                <td>Passes Attempted</td>
                <td>{player_stats['passing']['passes_attempted']}</td>
            </tr>
            <tr>
                <td>Passes Completed</td>
                <td>{player_stats['passing']['passes_completed']}</td>
            </tr>
            <tr>
                <td>Pass Accuracy</td>
                <td>{player_stats['passing']['pass_accuracy_pct']:.1f}%</td>
            </tr>
            <tr>
                <td>Average Pass Distance</td>
                <td>{player_stats['passing']['avg_pass_distance_m']:.2f} m</td>
            </tr>
        </table>

        <h2>Positional & Tactical</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Average Position</td>
                <td>({player_stats['positional_advanced']['avg_position']['x']:.1f}, {player_stats['positional_advanced']['avg_position']['y']:.1f}) m</td>
            </tr>
            <tr>
                <td>Defensive Third Time</td>
                <td>{player_stats['positional_advanced']['zone_distribution']['defensive_third_pct']:.1f}%</td>
            </tr>
            <tr>
                <td>Middle Third Time</td>
                <td>{player_stats['positional_advanced']['zone_distribution']['middle_third_pct']:.1f}%</td>
            </tr>
            <tr>
                <td>Attacking Third Time</td>
                <td>{player_stats['positional_advanced']['zone_distribution']['attacking_third_pct']:.1f}%</td>
            </tr>
            <tr>
                <td>Field Coverage</td>
                <td>{player_stats['positional_advanced']['field_coverage_pct']:.1f}%</td>
            </tr>
            <tr>
                <td>Defensive Actions</td>
                <td>{player_stats['tactical']['defensive_actions']}</td>
            </tr>
            <tr>
                <td>Off-Ball Runs</td>
                <td>{player_stats['tactical']['off_ball_runs']}</td>
            </tr>
            <tr>
                <td>Forward Runs</td>
                <td>{player_stats['tactical']['forward_runs']}</td>
            </tr>
        </table>

        <div class="footer">
            <p>Generated by Football Analysis System | {datetime.now().strftime('%Y')}</p>
        </div>
    </div>
</body>
</html>
"""

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return filepath

    def generate_match_summary_report(self, all_stats):
        """
        Generate match summary report in HTML.

        Args:
            all_stats: All statistics dictionary

        Returns:
            str: Path to saved HTML report
        """
        filepath = os.path.join(self.reports_dir, 'match_summary_report.html')

        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Match Summary Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        .team-comparison {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin: 20px 0;
        }}
        .team-card {{
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .team-card.team1 {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }}
        .team-card.team2 {{
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            margin-top: 40px;
            text-align: center;
            color: #7f8c8d;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Match Summary Report</h1>
        <p><strong>Report Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>Match Information</h2>
        <p><strong>Duration:</strong> {all_stats['match_info']['duration_seconds']:.1f} seconds ({all_stats['match_info']['duration_seconds']/60:.1f} minutes)</p>
        <p><strong>Total Frames:</strong> {all_stats['match_info']['total_frames']}</p>

        <h2>Team Comparison</h2>
        <div class="team-comparison">
"""

        # Add team cards
        for team_id in [1, 2]:
            team_stats = all_stats['teams'].get(team_id)
            if team_stats:
                team_class = 'team1' if team_id == 1 else 'team2'
                html_content += f"""
            <div class="team-card {team_class}">
                <h3>Team {team_id}</h3>
                <p><strong>Players:</strong> {team_stats['player_count']}</p>
                <p><strong>Total Distance:</strong> {team_stats['total_distance_m']:.1f} m</p>
                <p><strong>Avg Distance/Player:</strong> {team_stats['avg_distance_per_player_m']:.1f} m</p>
                <p><strong>Total Sprints:</strong> {team_stats['total_sprints']}</p>
                <p><strong>Total Ball Touches:</strong> {team_stats['total_ball_touches']}</p>
                <p><strong>Avg Touches/Player:</strong> {team_stats['avg_touches_per_player']:.1f}</p>
            </div>
"""

        html_content += """
        </div>

        <h2>Top Performers</h2>
"""

        # Find top performers
        players = all_stats['players']

        # Most distance
        max_distance_player = max(players.items(), key=lambda x: x[1]['movement']['total_distance_m'])
        # Fastest speed
        max_speed_player = max(players.items(), key=lambda x: x[1]['movement']['top_speed_kmh'])
        # Most passes
        max_passes_player = max(players.items(), key=lambda x: x[1]['passing']['passes_attempted'])

        html_content += f"""
        <table>
            <tr>
                <th>Category</th>
                <th>Player</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Most Distance Covered</td>
                <td>Player {max_distance_player[0]}</td>
                <td>{max_distance_player[1]['movement']['total_distance_m']:.1f} m</td>
            </tr>
            <tr>
                <td>Fastest Speed</td>
                <td>Player {max_speed_player[0]}</td>
                <td>{max_speed_player[1]['movement']['top_speed_kmh']:.1f} km/h</td>
            </tr>
            <tr>
                <td>Most Passes</td>
                <td>Player {max_passes_player[0]}</td>
                <td>{max_passes_player[1]['passing']['passes_attempted']}</td>
            </tr>
        </table>

        <div class="footer">
            <p>Generated by Football Analysis System | {datetime.now().strftime('%Y')}</p>
        </div>
    </div>
</body>
</html>
"""

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return filepath
