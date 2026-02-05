
# Create a script to take 4 videos and create a single video with a 2x2 grid layout.
import cv2
import numpy as np
# import sys
import os
from glob import glob

def create_quad_video (video_paths, output_path):
    
    caps = [cv2.VideoCapture(path) for path in video_paths]
    
    # Get properties for the videos
    # for cap in caps:
    #     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    #     fps = cap.get(cv2.CAP_PROP_FPS)
    #     print(f"Video {cap} properties: width={width}, height={height}, fps={fps}")
    # Video < cv2.VideoCapture 0000026750909CF0> properties: width=960, height=540, fps=25.0
    # Video < cv2.VideoCapture 0000026759152B90> properties: width=640, height=360, fps=50.0

    width = 640
    height = 360
    fps = 30.0

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height * 2))
    
    while True:
        frames = []
        return_values = []
        for cap in caps:
            ret, frame = cap.read()
            return_values.append(ret)
            if not ret:
                frames.append(np.zeros((height, width, 3), dtype=np.uint8))
            else:
                frames.append(frame)
        
        # if all (frame is None for frame in frames):
        #     break
        if all (ret is False for ret in return_values):
            break
        
        # Resize the frames to ensure they fit in the grid
        frames = [cv2.resize (frame, (width, height)) for frame in frames]

        # Add a border around each frame
        border_color = (0, 0, 0)
        thickness = 5
        frames = [cv2.rectangle (frame, (0, 0), (width - 1, height - 1), border_color, thickness)
                   for frame in frames]

        # Stack the video frames in a 2x2 grid
        top_row = np.hstack ((frames[0], frames[1]))
        bottom_row = np.hstack ((frames[2], frames[3]))
        combined_frame = np.vstack ((top_row, bottom_row))
        
        out.write(combined_frame)
    
    for cap in caps:
        cap.release()
    out.release()
    cv2.destroyAllWindows()

# Example usage:
# python quad_videos.py video1.mp4 video2.mp4 video3.mp4 video4.mp4 output.avi

if __name__ == "__main__":
    # Use glob to create a list of all videos that start with 'out'
    video_paths = glob("out_*_onnx_*.mp4")
    output_path = "out_all_onnx.avi"
    create_quad_video (video_paths, output_path)
