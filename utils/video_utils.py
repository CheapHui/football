import cv2

def read_video(video_path, max_frames=None):
    """
    Read video frames.

    Args:
        video_path: Path to video file
        max_frames: Maximum number of frames to read (None = all frames)
                   For full matches, use max_frames=7200 (5 minutes at 24fps)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_count += 1

        # Stop if we've reached max_frames
        if max_frames is not None and frame_count >= max_frames:
            print(f"Loaded {frame_count} frames (limited to avoid memory issues)")
            break

    cap.release()
    return frames

def save_video(ouput_video_frames,output_video_path):
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, 24, (ouput_video_frames[0].shape[1], ouput_video_frames[0].shape[0]))
    for frame in ouput_video_frames:
        out.write(frame)
    out.release()
