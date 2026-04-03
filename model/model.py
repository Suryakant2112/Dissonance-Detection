import torch
import torch.nn as nn
import torch.nn.functional as F

class DissonanceFusionModel(nn.Module):
    def __init__(self, text_dim=768, img_dim=512, audio_dim=40, hidden_dim=128):
        super(DissonanceFusionModel, self).__init__()
        
        # Projection (resize all modalities to the same dimension)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        
        # Dissonance Gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Classifier (between 0 and 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, text, img, audio):
        # project
        t_h = F.relu(self.text_proj(text))
        v_h = F.relu(self.img_proj(img))
        a_h = F.relu(self.audio_proj(audio))
        
        conflict_input = torch.cat([t_h, v_h], dim=-1)
        gate_score = self.gate(conflict_input)
        # score high, conflict detected, rely more on audio
        
        combined = torch.cat([t_h, v_h, a_h], dim=-1)
        
        output = self.classifier(combined)
        return output, gate_score