import torch 
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

class MSADataset(Dataset): 
    def __init__(self, csv_file, text_npy, img_npy, audio_npy, mode='train'):
        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df['mode'] == mode].reset_index(drop=True)

        self.text_feats = np.load(text_npy)
        self.img_feats = np.load(img_npy)
        self.audio_feats = np.load(audio_npy)

        self.indices = pd.read_csv(csv_file)
        self.indices = self.indices[self.indices['mode'] == mode].index.tolist()

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        feat_idx = self.indices[idx]

        return {
            'text': torch.tensor(self.text_feats[feat_idx], dtype=torch.float32),
            'image': torch.tensor(self.img_feats[feat_idx], dtype=torch.float32),
            'audio': torch.tensor(self.audio_feats[feat_idx], dtype=torch.float32),
            'label': torch.tensor(self.df.iloc[idx]['label'], dtype=torch.float32)
        }

train_ds = MSADataset('label.csv', 'text_features.npy', 'image_features.npy', 'audio_features.npy', mode='train')
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

sample = next(iter(train_loader))
print(f"Batch shapes : Text: {sample['text'].shape}, Image: {sample['image'].shape}, Audio: {sample['audio'].shape}, Label: {sample['label'].shape}")