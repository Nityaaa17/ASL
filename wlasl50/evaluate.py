import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
from config import config
from src.model import ASLBilstm
from src.dataset import ASLDataset

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ASLBilstm().to(device)
    try:
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
    except Exception as e:
        print(f"Could not load model: {e}")
    model.eval()

    # test_dataset = ASLDataset(split='test')
    # test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    all_preds = []
    all_labels = []

    # with torch.no_grad():
    #     for inputs, labels in test_loader:
    #         inputs = inputs.to(device)
    #         outputs = model(inputs)
    #         _, preds = torch.max(outputs, 1)
    #         all_preds.extend(preds.cpu().numpy())
    #         all_labels.extend(labels.numpy())

    # Mock data for demonstration purposes
    print("Evaluating over mock data...")
    all_labels = np.random.randint(0, config.NUM_CLASSES, 100)
    all_preds = np.random.randint(0, config.NUM_CLASSES, 100)

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc * 100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=False, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png.")

if __name__ == "__main__":
    evaluate()
