import torch
import torch.nn as nn

class ContactDiscriminator(nn.Module):
    """
    A compact discriminator focused on hand/foot dynamics and object contact.
    """
    def __init__(self, num_points=1024, hidden_dim=256):
        super().__init__()
        
        # 1. Inputs: 
        # Hands: [Batch, T, 2, 3] (Left/Right)
        # Feet: [Batch, T, 2, 3] (Left/Right)
        # Object sampled points: [Batch, T, M, 3]
        
        # We flatten these to process per frame
        # (2*3) + (2*3) + (M*3) -> typically M is small here, e.g., 64 points
        # For simplicity, let's assume we pass in a feature vector per frame
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1) # Output a score for each frame
        )

    def forward(self, x):
        """
        x: [Batch, T, hidden_dim] - feature vector containing joint-object distances
        """
        # Score for every frame
        return self.net(x) # [Batch, T, 1]