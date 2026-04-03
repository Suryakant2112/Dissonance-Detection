import torch
from transformers import DistilBertTokenizer, DistilBertModel
import numpy as np 
import pandas as pd
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(device).eval()

df = pd.read_csv('label.csv')

text_data = df['text'].tolist()

all_embeddings = []

for text in tqdm(text_data):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(embeddings)

# Combining all the embeddings into one matrix of shape (number of sentences, 768)
np.save('text_features.npy', np.vstack(all_embeddings))

print("Text features have been extracted and saved to 'text_features.npy")
