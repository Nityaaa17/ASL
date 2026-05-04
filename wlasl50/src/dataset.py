import torch
from torch.utils.data import Dataset
from config import config

class ASLDataset(Dataset):
    def __init__(self, split='train'):
        """
        PyTorch Dataset for WLASL50
        :param split: 'train', 'val', or 'test'
        """
        self.split = split
        self.data = []
        self.labels = []
        
        self.load_data()
        
    def load_data(self):
        """
        Load list of files and corresponding labels based on the split
        """
        pass
        
    def __len__(self):
        # Dummy length
        return 100 if not self.data else len(self.data)
        
    def __getitem__(self, idx):
        # file_path = self.data[idx]
        # label = self.labels[idx]
        
        # Load .npy
        # sequence = np.load(file_path)
        
        # Apply padding/truncation
        # return torch.tensor(sequence, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
        
        # Dummy return to avoid errors if run immediately
        return torch.zeros((config.MAX_FRAMES, config.INPUT_SIZE)), torch.tensor(0)
