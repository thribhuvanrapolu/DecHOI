import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Encodes the diffusion time step 't' into a vector.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class BPSEncoder(nn.Module):
    """
    Compresses the 1024x3 BPS points into a single feature vector.
    """
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3072, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, hidden_dim)
        )

    def forward(self, bps):
        batch_size = bps.shape[0]
        flattened_bps = bps.view(batch_size, -1) 
        return self.net(flattened_bps)           

class TrajectoryGenerator(nn.Module):
    """
    The main Diffusion Transformer network using Cross-Attention for text.
    """
    def __init__(self, seq_len=120, obj_pose_dim=12, human_pose_dim=66, text_emb_dim=512, hidden_dim=256, num_layers=4, num_heads=8):
        super().__init__()
        
        # 1. Encoders
        self.bps_encoder = BPSEncoder(hidden_dim=hidden_dim)
        self.time_encoder = SinusoidalPositionEmbeddings(dim=hidden_dim)
        self.text_proj = nn.Linear(text_emb_dim, hidden_dim)
        
        # 2. Sequence Positional Encoding (NEW)
        # A learned embedding for the 120 frames so the network knows the time order
        self.seq_pos_emb = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        
        # 3. MLP to create "Input X"
        concat_dim = obj_pose_dim + human_pose_dim + hidden_dim
        self.input_mlp = nn.Linear(concat_dim, hidden_dim)
        
        # 4. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4, 
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 5. Final output layer
        self.output_proj = nn.Linear(hidden_dim, 6)

    def forward(self, noisy_obj_pose, noisy_human_pose, bps, text_emb, time_step):
        batch_size, seq_len, _ = noisy_obj_pose.shape
        
        # 1. Encode Object Geometry (BPS)
        bps_feat = self.bps_encoder(bps) 
        bps_feat_seq = bps_feat.unsqueeze(1).expand(-1, seq_len, -1) 
        
        # 2. Build "Input X" via Concatenation
        combined_features = torch.cat([noisy_obj_pose, noisy_human_pose, bps_feat_seq], dim=-1)
        x = self.input_mlp(combined_features) 
        
        # 3. Add Diffusion Time Step Embedding 
        time_feat = self.time_encoder(time_step) 
        time_feat_seq = time_feat.unsqueeze(1).expand(-1, seq_len, -1) 
        x = x + time_feat_seq 
        
        # 4. Add Sequence Positional Encoding (NEW)
        x = x + self.seq_pos_emb
        
        # 5. Prepare Text for Cross-Attention
        text_feat = self.text_proj(text_emb) 
        memory = text_feat.unsqueeze(1) 
        
        # 6. Pass through Transformer Decoder
        out = self.transformer(tgt=x, memory=memory) 
        
        # 7. Predict the clean 3D paths
        predictions = self.output_proj(out) 
        
        return predictions

# --- Quick Test ---
if __name__ == "__main__":
    batch_size = 32
    
    dummy_noisy_obj = torch.randn(batch_size, 120, 12)
    dummy_noisy_human = torch.randn(batch_size, 120, 66) 
    dummy_bps = torch.randn(batch_size, 1024, 3)
    dummy_text_emb = torch.randn(batch_size, 512) 
    dummy_time = torch.randint(0, 1000, (batch_size,)) 
    
    model = TrajectoryGenerator()
    
    prediction = model(dummy_noisy_obj, dummy_noisy_human, dummy_bps, dummy_text_emb, dummy_time)
    print("Predicted output shape:", prediction.shape) 