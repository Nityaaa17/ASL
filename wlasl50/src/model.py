import torch
import torch.nn as nn
from config import config

class ASLBilstm(nn.Module):
    def __init__(self):
        super(ASLBilstm, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=config.INPUT_SIZE,
            hidden_size=config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            batch_first=True,
            bidirectional=config.BIDIRECTIONAL,
            dropout=config.DROPOUT if config.NUM_LAYERS > 1 else 0
        )
        
        lstm_out_dim = config.HIDDEN_SIZE * 2 if config.BIDIRECTIONAL else config.HIDDEN_SIZE
        
        self.fc = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(64, config.NUM_CLASSES)
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)
        
        # Use output from the last time step
        last_out_step = lstm_out[:, -1, :] 
        
        out = self.fc(last_out_step)
        
        return out
