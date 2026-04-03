# Multimodal Sentiment Analysis with Dissonance Detection

This project performs sentiment analysis using Text, Image, and Audio modalities and detects dissonance (conflict) between modalities such as sarcasm.

## Project Pipeline

Text → DistilBERT → Text Features (768)
Image → ResNet18 → Image Features (512)
Audio → MFCC → Audio Features (40)

All features are fused using a Dissonance Fusion Neural Network to predict sentiment score.

## Model Architecture

- Text Feature Extractor: DistilBERT
- Image Feature Extractor: ResNet18
- Audio Feature Extractor: MFCC (Librosa)
- Fusion Model: Dissonance Gate + Neural Network
- Loss Function: MSE Loss
- Optimizer: AdamW

## Dissonance Gate

The model includes a gate mechanism that detects conflict between Text and Image modalities.
If gate score → 1 → High conflict
If gate score → 0 → Low conflict

## Results

### Prediction vs Actual Sentiment
![Sentiment Accuracy](results/sentiment_accuracy.png)

### Dissonance Score Distribution
![Dissonance Distribution](results/dissonance_distribution.png)

## How to Run

### Step 1 — Extract Features
```bash
python feature_extraction/text_feature_extraction.py
python feature_extraction/image_feature_extraction.py
python feature_extraction/audio_feature_extraction.py
```


### Step 2 — Train Model
```bash
python training/train.py
```


### Step 3 — Analyze Results
```bash
python analysis/analyze.py
```


## Technologies Used
- Python
- PyTorch
- Transformers (HuggingFace)
- Librosa
- ResNet18
- DistilBERT
