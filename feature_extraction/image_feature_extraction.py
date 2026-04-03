import torch
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from torchvision import models, transforms
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

df = pd.read_csv('label.csv')

resnet = models.resnet18(pretrained=True)

resnet = torch.nn.Sequential(*(list(resnet.children())[:-1])).to(device).eval()

preprocess  =transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]),
])

image_embeddings = []

for _, row in tqdm(df.iterrows(), total = len(df)):
    img_path = os.path.join(str(row['video_id']), f"{row['clip_id']}.jpg")

    if os.path.exists(img_path):
        img = Image.open(img_path).convert('RGB')
        img_tensors = preprocess(img).unsqueeze(0).to(device)
        # new shape = (1, 3, 224, 224) ie. batch size of 1, 3 color channels, and 224x224 pixels

        with torch.no_grad():
            features = resnet(img_tensors).flatten().cpu().numpy()
            # feature size is 512 number per image.
        image_embeddings.append(features)
    else:
        image_embeddings.append(np.zeros(512))

np.save('image_features.npy', np.vstack(image_embeddings))
# shape - (number of images, 512) where 512 is the number of features extracted by resnet18

print("Image features have been extracted and saved to 'image_features.npy'")

