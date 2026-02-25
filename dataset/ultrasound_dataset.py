import cv2
import torch
from torch.utils.data import Dataset
from utils.seed import set_seed

class UltraSoundDataset(torch.utils.data.Dataset):
    def __init__(self, df, transform, mode='train', seed=42):
        self.transform = transform
        self.df = df
        self.mode = mode
        self.seed = seed
        set_seed(self.seed)

        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load and transform image
        image = cv2.imread(row['image_path'])
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = self.transform(image=image)['image']
        image = image.float() / 255.0
        


        return {
            'image': image,
            'label': torch.tensor(row['label'], dtype=torch.float).unsqueeze(0)
        }