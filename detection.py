from utils import read_video, save_video
from ultralytics import YOLO
from trackers import Tracker
import cv2

def main():
    print("=" * 50)
    print("Football Analysis Detection Module")
    print("=" * 50)
    
    # Read Video
    video_frames = read_video('input_videos/trial.mp4')

    # Initialize Tracker
    tracker = Tracker('models/yolo11n.pt')

    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=False)
    # Get object positions 
    tracker.add_position_to_tracks(tracks)



    # Draw Annotations
    annotated_frames = tracker.draw_annotations(video_frames, tracks, )

    # Save Annotated Video
    save_video(annotated_frames, 'output_videos/annotated_video.mp4')

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()