import torch
import torch.nn as nn
from .trajectory_generator import SinusoidalPositionEmbeddings, BPSEncoder

class ActionGenerator(nn.Module):
    """
    Synthesizes detailed joint motions conditioned on global trajectories.
    """
    def __init__(self, seq_len=120, obj_pose_dim=12, human_pose_dim=66, text_emb_dim=512, hidden_dim=256, num_layers=4, num_heads=8):
        super().__init__()
        
        # 1. Encoders (Reused logic from TG)
        self.bps_encoder = BPSEncoder(hidden_dim=hidden_dim)
        self.time_encoder = SinusoidalPositionEmbeddings(dim=hidden_dim)
        self.text_proj = nn.Linear(text_emb_dim, hidden_dim)
        self.seq_pos_emb = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        
        # 2. Input MLP for AG
        # Input features: 6 (Clean 3D paths) + 66 (Noisy rotations) + 256 (BPS)
        # Note: Paper says AG replaces global positions with clean trajectories.
        concat_dim = 6 + human_pose_dim + hidden_dim
        self.input_mlp = nn.Linear(concat_dim, hidden_dim)
        
        # 3. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4, 
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 4. Final output layer
        # Predicts full human pose (66) and object pose (12) [cite: 158]
        self.output_proj = nn.Linear(hidden_dim, human_pose_dim + obj_pose_dim)

    def forward(self, clean_trajectories, noisy_human_poses, bps, text_emb, time_step):
        """
        clean_trajectories: [Batch, 120, 6] (3 for obj, 3 for human root)
        noisy_human_poses: [Batch, 120, 66] (Noisy joint rotations)
        """
        batch_size, seq_len, _ = noisy_human_poses.shape
        
        # Encode Geometry
        bps_feat = self.bps_encoder(bps) 
        bps_feat_seq = bps_feat.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Create Input X: Concatenate clean paths + noisy poses + geometry 
        combined = torch.cat([clean_trajectories, noisy_human_poses, bps_feat_seq], dim=-1)
        x = self.input_mlp(combined)
        
        # Add Time and Positional Embeddings
        time_feat = self.time_encoder(time_step).unsqueeze(1).expand(-1, seq_len, -1)
        x = x + time_feat + self.seq_pos_emb
        
        # Text Cross-Attention
        memory = self.text_proj(text_emb).unsqueeze(1)
        
        # Decode
        out = self.transformer(tgt=x, memory=memory)
        
        # Predict the clean poses (78 total values) [cite: 158]
        return self.output_proj(out)