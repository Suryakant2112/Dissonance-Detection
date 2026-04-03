import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

from model import DissonanceFusionModel
from data_preparation import MSADataset 

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = DissonanceFusionModel().to(DEVICE)
try:
    model.load_state_dict(torch.load('dissonance_model.pth', map_location=DEVICE))
    print("Model weights loaded successfully.")
except FileNotFoundError:
    print("Error: 'dissonance_model.pth' not found. Run train.py first!")
    exit()

model.eval()

test_ds = MSADataset(
    csv_file='label.csv', 
    text_npy='text_features.npy', 
    img_npy='image_features.npy', 
    audio_npy='audio_features.npy', 
    mode='test'
)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

all_preds = []
all_labels = []
all_gate_scores = []

print("Analyzing Test Set...")
with torch.no_grad():
    for batch in test_loader:
        t = batch['text'].to(DEVICE)
        v = batch['image'].to(DEVICE)
        a = batch['audio'].to(DEVICE)
        label = batch['label'].item()
        
        pred, gate_score = model(t, v, a)
        
        all_preds.append(pred.item())
        all_labels.append(label)
        all_gate_scores.append(gate_score.item())

mae = mean_absolute_error(all_labels, all_preds)
corr, _ = pearsonr(all_labels, all_preds)

print(f"\n--- Performance Metrics ---")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Pearson Correlation: {corr:.4f}")

# Prediction Accuracy
plt.figure(figsize=(10, 5))
plt.scatter(all_labels, all_preds, alpha=0.5, color='blue', label='Data Points')
plt.plot([-3, 3], [-3, 3], color='red', linestyle='--', label='Perfect Prediction') 
plt.title('Predicted vs Actual Sentiment')
plt.xlabel('Ground Truth (Labels)')
plt.ylabel('Model Predictions')
plt.legend()
plt.grid(True)
plt.savefig('sentiment_accuracy.png')

# how often the model detected "conflict" between modalities
plt.figure(figsize=(10, 5))
plt.hist(all_gate_scores, bins=20, color='purple', edgecolor='black')
plt.title('Distribution of Dissonance (Gate) Scores')
plt.xlabel('Gate Score (Close to 1 = High Dissonance/Conflict)')
plt.ylabel('Frequency')
plt.savefig('dissonance_distribution.png')

print("Saved: 'sentiment_accuracy.png' and 'dissonance_distribution.png'")