import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from src.utils import extract_landmarks_from_frame

def process_video(video_path, output_path, holistic):
    cap = cv2.VideoCapture(video_path)
    frames_landmarks = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        landmarks = extract_landmarks_from_frame(frame, holistic)
        
        # If landmarks missing, pad with zeros
        if landmarks is None:
            landmarks = np.zeros(config.INPUT_SIZE)
            
        frames_landmarks.append(landmarks)
        
    cap.release()
    
    if len(frames_landmarks) > 0:
        np.save(output_path, np.array(frames_landmarks))

def main():
    os.makedirs(config.LANDMARK_DIR, exist_ok=True)
    
    if not os.path.exists(config.VIDEO_DIR):
        print(f"Video directory {config.VIDEO_DIR} does not exist.")
        return

    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    videos = [f for f in os.listdir(config.VIDEO_DIR) if f.endswith('.mp4')]
    print(f"Found {len(videos)} videos to process.")
    
    for video in tqdm(videos):
        video_path = os.path.join(config.VIDEO_DIR, video)
        output_path = os.path.join(config.LANDMARK_DIR, video.replace('.mp4', '.npy'))
        
        if not os.path.exists(output_path):
            process_video(video_path, output_path, holistic)

if __name__ == "__main__":
    main()
