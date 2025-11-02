
from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import cv2
import sys
sys.path.append('../')
from utils import get_center_of_bbox, get_bbox_width, get_foot_position

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()

    def add_position_to_tracks(self,tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    if object == 'ball':
                        position= get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object][frame_num][track_id]['position'] = position

    def filter_stationary_ball_detections(self, ball_positions, movement_threshold=5, window_size=10):
        """
        Filter out stationary objects (like penalty spots) that are incorrectly detected as balls.
        Real balls should move, penalty spots stay in the same position.
        Uses camera-adjusted positions to account for camera movement.
        """
        filtered_positions = []

        for i, frame_ball in enumerate(ball_positions):
            if 1 not in frame_ball or not frame_ball[1].get('bbox'):
                filtered_positions.append({})
                continue

            # Use camera-adjusted position if available, otherwise fall back to regular position
            current_position = frame_ball[1].get('position_adjusted')
            if current_position is None:
                current_position = frame_ball[1].get('position')
            if current_position is None:
                current_bbox = frame_ball[1]['bbox']
                current_position = get_center_of_bbox(current_bbox)

            # Check movement in surrounding frames
            is_moving = False
            check_start = max(0, i - window_size)
            check_end = min(len(ball_positions), i + window_size)

            for j in range(check_start, check_end):
                if j == i or 1 not in ball_positions[j] or not ball_positions[j].get(1, {}).get('bbox'):
                    continue

                # Use camera-adjusted position
                other_position = ball_positions[j][1].get('position_adjusted')
                if other_position is None:
                    other_position = ball_positions[j][1].get('position')
                if other_position is None:
                    other_bbox = ball_positions[j][1]['bbox']
                    other_position = get_center_of_bbox(other_bbox)

                # Calculate distance between current and other position (camera-adjusted)
                distance = np.sqrt((current_position[0] - other_position[0])**2 +
                                 (current_position[1] - other_position[1])**2)

                if distance > movement_threshold:
                    is_moving = True
                    break

            # Keep detection only if ball is moving
            if is_moving:
                filtered_positions.append(frame_ball)
            else:
                filtered_positions.append({})

        return filtered_positions

    def validate_ball_near_players(self, ball_positions, player_tracks, max_distance=300):
        """
        Additional validation: Real ball should be reasonably close to players at some point.
        Penalty spots are usually in specific areas and may be far from all players.
        Uses camera-adjusted positions to account for camera movement.
        """
        validated_positions = []

        for frame_num, frame_ball in enumerate(ball_positions):
            if 1 not in frame_ball or not frame_ball[1].get('bbox'):
                validated_positions.append({})
                continue

            # Use camera-adjusted position if available
            ball_position = frame_ball[1].get('position_adjusted')
            if ball_position is None:
                ball_position = frame_ball[1].get('position')
            if ball_position is None:
                ball_bbox = frame_ball[1]['bbox']
                ball_position = get_center_of_bbox(ball_bbox)

            # Check if ball is near any player in current frame or nearby frames
            is_near_players = False
            check_range = 5  # Check 5 frames before and after

            for check_frame in range(max(0, frame_num - check_range),
                                    min(len(player_tracks), frame_num + check_range + 1)):
                if not player_tracks[check_frame]:
                    continue

                for player_id, player_info in player_tracks[check_frame].items():
                    # Use camera-adjusted position for players too
                    player_position = player_info.get('position_adjusted')
                    if player_position is None:
                        player_position = player_info.get('position')
                    if player_position is None:
                        player_bbox = player_info['bbox']
                        player_position = get_center_of_bbox(player_bbox)

                    distance = np.sqrt((ball_position[0] - player_position[0])**2 +
                                     (ball_position[1] - player_position[1])**2)

                    if distance < max_distance:
                        is_near_players = True
                        break

                if is_near_players:
                    break

            if is_near_players:
                validated_positions.append(frame_ball)
            else:
                validated_positions.append({})

        return validated_positions

    def interpolate_ball_positions(self,ball_positions):
        ball_positions = [x.get(1,{}).get('bbox',[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions,columns=['x1','y1','x2','y2'])

        # Interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1: {"bbox":x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions

    def detect_frames(self, frames, conf_threshold=0.1):
        batch_size=20
        detections = []
        for i in range(0,len(frames),batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size],conf=conf_threshold)
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path,'rb') as f:
                tracks = pickle.load(f)
            return tracks

        # Use higher confidence threshold (0.15) to reduce false ball detections
        detections = self.detect_frames(frames, conf_threshold=0.15)

        tracks={
            "players":[],
            "referees":[],
            "ball":[]
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}

            # Covert to supervision Detection format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Convert GoalKeeper to player object
            for object_ind , class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == "goalkeeper":
                    detection_supervision.class_id[object_ind] = cls_names_inv["player"]

            # Track Objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv['player']:
                    tracks["players"][frame_num][track_id] = {"bbox":bbox}

                # Handle referee class if it exists in the model
                if 'referee' in cls_names_inv and cls_id == cls_names_inv['referee']:
                    tracks["referees"][frame_num][track_id] = {"bbox":bbox}

            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]

                if cls_id == cls_names_inv['ball']:
                    tracks["ball"][frame_num][1] = {"bbox":bbox}

        if stub_path is not None:
            with open(stub_path,'wb') as f:
                pickle.dump(tracks,f)

        return tracks
    
    def draw_ellipse(self,frame,bbox,color,track_id=None):
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center,y2),
            axes=(int(width), int(0.35*width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color = color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        rectangle_width = 40
        rectangle_height=20
        x1_rect = x_center - rectangle_width//2
        x2_rect = x_center + rectangle_width//2
        y1_rect = (y2- rectangle_height//2) +15
        y2_rect = (y2+ rectangle_height//2) +15

        if track_id is not None:
            cv2.rectangle(frame,
                          (int(x1_rect),int(y1_rect) ),
                          (int(x2_rect),int(y2_rect)),
                          color,
                          cv2.FILLED)
            
            x1_text = x1_rect+12
            if track_id > 99:
                x1_text -=10
            
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text),int(y1_rect+15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,0,0),
                2
            )

        return frame

    def draw_traingle(self,frame,bbox,color):
        y= int(bbox[1])
        x,_ = get_center_of_bbox(bbox)

        triangle_points = np.array([
            [x,y],
            [x-10,y-20],
            [x+10,y-20],
        ])
        cv2.drawContours(frame, [triangle_points],0,color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points],0,(0,0,0), 2)

        return frame

    def draw_team_ball_control(self,frame,frame_num,team_ball_control):
        # Draw a semi-transparent rectaggle 
        overlay = frame.copy()
        cv2.rectangle(overlay, (1350, 850), (1900,970), (255,255,255), -1 )
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        team_ball_control_till_frame = team_ball_control[:frame_num+1]
        # Get the number of time each team had ball control
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==2].shape[0]
        if team_1_num_frames + team_2_num_frames == 0:
            return frame    
        team_1 = team_1_num_frames/(team_1_num_frames+team_2_num_frames)
        team_2 = team_2_num_frames/(team_1_num_frames+team_2_num_frames)

        cv2.putText(frame, f"Team 1 Ball Control: {team_1*100:.2f}%",(1400,900), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)
        cv2.putText(frame, f"Team 2 Ball Control: {team_2*100:.2f}%",(1400,950), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)

        return frame

    def draw_annotations(self,video_frames, tracks, team_ball_control):
        output_video_frames= []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks.get("referees", [{}])[frame_num] if "referees" in tracks and frame_num < len(tracks["referees"]) else {}

            # Draw Players
            for track_id, player in player_dict.items():
                color = player.get("team_color",(0,0,255))
                frame = self.draw_ellipse(frame, player["bbox"],color, track_id)

                if player.get('has_ball',False):
                    frame = self.draw_traingle(frame, player["bbox"],(0,0,255))

            # Draw Referee (if available)
            if referee_dict:
                for _, referee in referee_dict.items():
                    frame = self.draw_ellipse(frame, referee["bbox"],(0,255,255))

            # Draw ball
            for track_id, ball in ball_dict.items():
                frame = self.draw_traingle(frame, ball["bbox"],(0,255,0))

            # Draw Team Ball Control
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)

            output_video_frames.append(frame)

        return output_video_frames
