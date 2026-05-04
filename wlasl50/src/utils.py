import numpy as np
import torch
import cv2

def pad_sequence(batch):
    """
    Collate function for DataLoader to pad sequences of different lengths
    """
    sequences, labels = zip(*batch)
    padded_seqs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    labels = torch.stack(labels)
    
    return padded_seqs, labels

def normalize_landmarks(landmarks):
    """
    Normalize landmarks relative to a specific point (e.g., wrist) or scale to range.
    """
    return landmarks

def extract_landmarks_from_frame(frame, holistic_model):
    """
    Given a raw image frame, return a flattened array of landmarks using MediaPipe Holistic.
    """
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    
    results = holistic_model.process(image_rgb)
    
    # We extract left hand and right hand points (21 * 3 = 63 coords each)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(63)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(63)
    
    landmarks = np.concatenate([lh, rh])
    
    if np.sum(landmarks) == 0:
        return None
        
    return landmarks
