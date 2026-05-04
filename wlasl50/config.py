import os

# Hyperparameters and Configuration
class Config:
    # Basic
    SEED = 42
    NUM_CLASSES = 50
    
    # Paths
    DATA_DIR = "data"
    VIDEO_DIR = os.path.join(DATA_DIR, "videos")
    LANDMARK_DIR = os.path.join(DATA_DIR, "landmarks")
    MODEL_SAVE_PATH = "best_model.pth"
    
    # Model
    INPUT_SIZE = 126 # E.g., 2 hands (21 * 3) * 2 = 126 coordinates
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    BIDIRECTIONAL = True
    DROPOUT = 0.5
    
    # Training
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 100
    PATIENCE = 10  # For early stopping
    
    # Data processing
    MAX_FRAMES = 50

config = Config()
