import cv2
import torch
import numpy as np
import mediapipe as mp
from config import config
from src.model import ASLBilstm
from src.utils import extract_landmarks_from_frame, normalize_landmarks

def live_inference():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ASLBilstm().to(device)
    try:
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
    except Exception as e:
        print(f"Failed to load model weights: {e}")
    model.eval()

    # MediaPipe setup
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    cap = cv2.VideoCapture(0)
    sequence = []
    
    # Mock class map
    class_map = {i: f"Class {i}" for i in range(config.NUM_CLASSES)}

    print("Starting webcam... Press 'q' to quit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Extract landmarks
        landmarks = extract_landmarks_from_frame(frame, holistic)
        
        if landmarks is not None:
            normalized_landmarks = normalize_landmarks(landmarks)
            sequence.append(normalized_landmarks)
            
            # Keep sequence length up to MAX_FRAMES
            if len(sequence) > config.MAX_FRAMES:
                sequence = sequence[-config.MAX_FRAMES:]
            
            if len(sequence) == config.MAX_FRAMES:
                input_tensor = torch.tensor(np.array(sequence), dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    _, predicted = torch.max(output, 1)
                    prediction = predicted.item()
                    prediction_label = class_map.get(prediction, "Unknown")
                    
                    cv2.putText(frame, f"Pred: {prediction_label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('ASL Inference', frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    live_inference()
