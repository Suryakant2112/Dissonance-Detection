import librosa
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('label.csv')

audio_features = []

for _,row in tqdm(df.iterrows(), total = len(df)):
    video_path = os.path.join(str(row['video_id']), f"{row['clip_id']}.mp4")
    if os.path.exists(video_path):
        try:
            y, sr = librosa.load(video_path, sr = 22050)
            # y is audio signal and sr is sampling rate set to 22050 Hz

            if(len(y) > 0):
                mfccs = librosa.feature.mfcc(y = y, sr = sr, n_mfcc = 40)
                # shape - (40, time frames) where 40 is the number of MFCC features and time frames depend on the length of the audio

                mfcc_scaled = np.mean(mfccs.T, axis = 0)
                # each audio has 40 features after scaling and averaging across time frames

                audio_features.append(mfcc_scaled)
            else:
                audio_features.append(np.zeros(40))
        except Exception as e:
            audio_features.append(np.zeros(40))
    else:
        audio_features.append(np.zeros(40))

np.save('audio_features.npy', np.vstack(audio_features))
# shape - (number of audio clips, 40) where 40 is the number of features extracted from each audio clip

print("Audio features have been extracted and saved to 'audio_features.npy'")
