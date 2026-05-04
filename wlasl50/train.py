import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import config
from src.dataset import ASLDataset
from src.model import ASLBilstm
from src.utils import pad_sequence

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset (placeholder)
    # train_dataset = ASLDataset(split='train')
    # val_dataset = ASLDataset(split='val')
    
    # Dataloaders
    # train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=pad_sequence)
    # val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=pad_sequence)

    model = ASLBilstm().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_val_loss = float('inf')
    patience_counter = 0

    print("Starting training...")
    for epoch in range(config.NUM_EPOCHS):
        # Training loop
        model.train()
        train_loss = 0.0
        # for inputs, labels in train_loader:
        #     inputs, labels = inputs.to(device), labels.to(device)
        #     optimizer.zero_grad()
        #     outputs = model(inputs)
        #     loss = criterion(outputs, labels)
        #     loss.backward()
        #     optimizer.step()
        #     train_loss += loss.item()
            
        # Validation loop
        model.eval()
        val_loss = 0.0
        # with torch.no_grad():
        #     for inputs, labels in val_loader:
        #         inputs, labels = inputs.to(device), labels.to(device)
        #         outputs = model(inputs)
        #         loss = criterion(outputs, labels)
        #         val_loss += loss.item()

        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"Model saved to {config.MODEL_SAVE_PATH}")
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print("Early stopping triggered")
                break

if __name__ == "__main__":
    train()
