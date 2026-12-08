import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class BaselineEncoder(nn.Module):
    """
    Baseline Temporal-Spatial GNN Encoder:
    Processes temporal waveforms and spatial coordinates across all nodes.
    """
    def __init__(self, in_channels=3, time_steps=500, hidden_dim=64, pos_dim=3):
        super(BaselineEncoder, self).__init__()
        self.time_steps = time_steps
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(in_channels=in_channels + 1, out_channels=32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        
        self.pos_encoder = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.spatial_gcn1 = GCNConv(hidden_dim * 16 + hidden_dim, hidden_dim)
        self.spatial_gcn2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, pos, edge_index, mask_channel):
        """Return one latent representation per node.

        Args:
            x: Waveforms shaped (nodes, time, components).
            pos: Node coordinates shaped (nodes, coordinate dimensions).
            edge_index: PyG connectivity tensor shaped (2, edges).
            mask_channel: Node mask shaped (nodes, 1); 1 observed, 0 target.
        """
        N, T, _ = x.shape
        
        # Append mask indicator -> Shape: (N, T, C+1)
        mask_expanded = mask_channel.unsqueeze(1).expand(-1, T, -1)
        x_in = torch.cat([x, mask_expanded], dim=-1)
        
        # Temporal Conv expects (N, Channels, T)
        x_in = x_in.transpose(1, 2)
        h_temp = self.temporal_encoder(x_in).view(N, -1) 
        
        h_pos = self.pos_encoder(pos)                     
        h = torch.cat([h_temp, h_pos], dim=-1)            
        
        # Spatial message passing across all nodes
        h = F.relu(self.spatial_gcn1(h, edge_index))
        h = F.relu(self.spatial_gcn2(h, edge_index))      
        
        return h


class BaselineDecoder(nn.Module):
    """
    Isolates the target node(s) using mask_channel and progressively upsamples
    latent features (N, hidden_dim) into waveforms of shape (T, C).
    """

    def __init__(self, in_channels=3, time_steps=6000, hidden_dim=256):
        super(BaselineDecoder, self).__init__()
        self.time_steps = time_steps
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim

        # 150 * (2 * 5 * 2 * 2) = 150 * 40 = 6000 time steps
        self.init_channels = 128
        self.init_steps = 150

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, self.init_channels * self.init_steps),
            nn.GELU(),
        )

        # Progressive upsampling along the temporal axis:
        # 150 -> 300 (stride=2) -> 1500 (stride=5) -> 3000 (stride=2) -> 6000 (stride=2)
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(128, 64, kernel_size=7, stride=5, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(32, in_channels, kernel_size=3, padding=1),
        )

        self.refine = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, h, mask_channel, pos=None, batch=None):
        """Decode waveforms for masked nodes from their latent representations.

        Args:
            h: Encoded node representations shaped (nodes, hidden_dim).
            mask_channel: Node mask shaped (nodes, 1); 1 observed, 0 target.
            pos: Unused by this decoder; accepted for the common decoder API.
            batch: Unused by this decoder; accepted for the common decoder API.

        Returns:
            Waveforms shaped (time, components) for one target, or
            (targets, time, components) for multiple targets.
        """
        T = self.time_steps

        # Match the original BaselineDecoder mask convention
        target_indices = torch.where(mask_channel.squeeze(-1) == 0.0)[0]
        if len(target_indices) == 0:
            target_indices = torch.where(mask_channel.squeeze(-1) != 1.0)[0]
        if len(target_indices) == 0:
            raise ValueError("No target nodes found in mask_channel.")

        h_target = h[target_indices]  # (num_targets, hidden_dim)
        num_targets = h_target.size(0)

        x = self.fc(h_target)  # (num_targets, init_channels * init_steps)
        x = x.view(num_targets, self.init_channels, self.init_steps)
        x = self.upsample(x)  # (num_targets, C, T_out)

        if x.size(-1) > T:
            x = x[..., :T]
        elif x.size(-1) < T:
            x = nn.functional.pad(x, (0, T - x.size(-1)))

        # Residual local refinement
        x = x + 0.5 * self.refine(x)

        out = x.transpose(1, 2)  # (num_targets, T, C)
        if out.size(0) == 1:
            out = out.squeeze(0)  # (T, C)

        return out