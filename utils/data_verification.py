import pandas as pd
import os

# df = pd.read_csv('C:\\Users\\Suryakant\\Desktop\\project\\msa_env\\label.csv')
df = pd.read_csv('label.csv')

def verify_data(df, base_path = '.'):
    missing_images = 0
    total = len(df)
    for _, row in df.iterrows():
        img_path = os.path.join(base_path, str(row['video_id']), f"{row['clip_id']}.jpg")
        if not os.path.exists(img_path):
            missing_images += 1
        
    print(f"Total Rows: {total}, Missing Images: {missing_images}", end='\r')
