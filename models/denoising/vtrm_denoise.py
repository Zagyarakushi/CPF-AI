import os
import torch
import torch.nn as nn
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Vision3DCore(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 1)
        )

    def forward(self, z_stack):
        return self.conv(z_stack)

class SymbolicToVision(nn.Module):
    def __init__(self, z_h_dim, channels):
        super().__init__()
        self.to_scale_shift = nn.Linear(z_h_dim, channels * 2)

    def forward(self, z_stack, z_h):
        """
        z_stack: (B, C, K, H, W)  tensor should be (1, 13, 1(for start), 128, F(no. of features) )
        z_h:     (B, D)
        """
        B, C, _, _, _ = z_stack.shape
        #print(f"z_h tensor: {z_h.shape} \tscale_shift: {self.to_scale_shift(z_h).shape}")
        z_global = z_h.mean(dim=1)  # [B, D]

        ss = self.to_scale_shift(z_global)  # [B, 2C]
        scale, shift = ss.chunk(2, dim=-1)

        scale = scale.view(B, C, 1, 1, 1)
        shift = shift.view(B, C, 1, 1, 1)

        return z_stack * (1 + scale) + shift

class VisualEncoder(nn.Module):
    def __init__(self, in_ch=13, grid_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, grid_ch, 3, padding=1),
            nn.GroupNorm(4, grid_ch),
            nn.GELU(),

            nn.Conv2d(grid_ch, grid_ch, 3, padding=1),
            nn.GroupNorm(4, grid_ch),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)
    
class VisionToSymbolic(nn.Module):
    def __init__(self, channels, z_h_dim):
        super().__init__()
        self.proj = nn.Linear(channels, z_h_dim)

    def forward(self, z_stack):
        # (B,C,K,H,W)
        #print(f"z_stack shape: {z_stack.shape}")
        x = z_stack.mean(dim=(1,2))
        # (B,W,H)

        

        x = x.permute(0,2,1)
        # (B,H,W)
        #x = self.proj(x)
        # (B,H,z_h_dim)

        return x


class ImageVisionTRM(nn.Module):
    def __init__(self,
                 embedding_dim,
                 in_ch=20,
                 grid_ch=32,
                 z_h_dim=64,
                 K=5,
                 vocab_size=50_000,
                 heads=4,
                 seq=128):
        super().__init__()
        self.K = K
        self.seq = seq
        self.F = embedding_dim
        self.seq = seq
        # Token → Vision
        self.image_encoder = VisualEncoder(in_ch, grid_ch)

        # Vision recursion
        self.vision_core = Vision3DCore(grid_ch)

        # Symbolic ↔ Vision
        self.sym_to_vis = SymbolicToVision(z_h_dim, grid_ch)

        self.vis_to_sym = VisionToSymbolic(grid_ch, z_h_dim)
        # Symbolic recurrence
        self.gru = nn.GRU(input_size=z_h_dim, hidden_size=z_h_dim, batch_first=True)

        # Prediction head
        self.head = nn.Linear(z_h_dim, vocab_size)

        self.update = nn.Sequential(
            nn.Linear(z_h_dim, z_h_dim),
            nn.LeakyReLU(),
            nn.Linear(z_h_dim, z_h_dim)
        )

    def forward(self, token):
        """
        token: (B, 13, 128, token_embedding)
        """
        B = token.size(0)
        device = token.device

        # Encode token
        z0 = self.image_encoder(token)                 # (B,C,H,W) -> (B, 32, 128, token_embedding)

        # Temporal stack
        z_stack = z0.unsqueeze(2).repeat(1,1,self.K,1,1)

        # Symbolic state
        z_h = torch.zeros(B, self.seq, self.gru.hidden_size, device=device)
        #print(f"Z_h stack shape: {z_h.shape}")
        for _ in range(self.K):
            # Symbolic → Vision
            z_stack = self.sym_to_vis(z_stack, z_h)

            # Vision recursion
            z_stack = z_stack + self.vision_core(z_stack)

            # Vision → Symbolic
            v = self.vis_to_sym(z_stack) #v = self.vis_to_sym(z_stack, z_h)
            #print(f"v shape: {v.shape}")
            z_h = z_h + self.update(v)

        #print(f"Z_h model tensor shape: {z_h.shape}")
        #z_h = z_h.mean(-1)          
        #z_h = z_h.transpose(1,2)    
        return self.head(z_h)
    
    

def accuracy_from_logits(logits, labels):
    # logits: (B, 128, vocab_size)
    # labels: (B, 128)
    preds = torch.argmax(logits, dim=-1)  # (B, 128)
    correct = (preds == labels).sum().item()
    return correct, labels.numel()  