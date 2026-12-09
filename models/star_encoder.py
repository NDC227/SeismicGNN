import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from models.star.star import TransformerModel


class STAREncoder(nn.Module):
    """Encode station waveforms, static metadata, and graph structure into per-station embeddings."""

    def __init__(self, in_channels=3, time_steps=None, hidden_dim=64, pos_dim=3, dropout_prob=0.1,
                 spatial_num_layers=2, spatial_num_heads=8, spatial_num_hidden=[64, 64], spatial_attn_num_hidden=2048,
                 temporal_num_layers=1, temporal_num_heads=8, temporal_num_hidden=[32, 64, 16]):
        """Initialize temporal, spatial, and dual-encoder transformer layers.

        Args:
            in_channels: Number of waveform channels per station.
            time_steps: Optional sequence length of input waveforms.
            hidden_dim: Embedding dimension across encoder layers.
            pos_dim: Number of static spatial or metadata features per node.
            dropout_prob: Dropout probability applied in attention and regularization layers.
            spatial_num_layers: Number of layers in each spatial transformer block.
            spatial_num_heads: Number of attention heads in spatial transformer blocks.
            spatial_num_hidden: Hidden layer widths for the static attribute MLP.
            spatial_attn_num_hidden: Feed-forward hidden dimension in spatial transformer blocks.
            temporal_num_layers: Number of layers in each temporal transformer encoder.
            temporal_num_heads: Number of attention heads in temporal transformer layers.
            temporal_num_hidden: Channel and pooling dimensions for the temporal TCN.
        """
        super(STAREncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.dropout_prob = dropout_prob

        spatial_num_layers = 3
        spatial_num_heads = 8
        spatial_num_hidden = [hidden_dim, hidden_dim]
        spatial_attn_num_hidden = 2048
        temporal_num_layers = 2
        temporal_num_heads = 8
        temporal_num_hidden = [hidden_dim, hidden_dim, hidden_dim]
        
        temporal_embedder_layers = [nn.Conv1d(in_channels=in_channels + 1, 
                                              out_channels=temporal_num_hidden[0], 
                                              kernel_size=7, 
                                              stride=2, 
                                              padding=3)]
        for i in range(1, len(temporal_num_hidden) - 1):
            temporal_embedder_layers.extend([nn.GELU(), nn.Conv1d(temporal_num_hidden[i-1], 
                                                                  temporal_num_hidden[i], 
                                                                  kernel_size=5, 
                                                                  stride=2, 
                                                                  padding=2)])
        temporal_embedder_layers.extend([nn.GELU(), nn.AdaptiveAvgPool1d(temporal_num_hidden[-1])])
        self.temporal_tcn = nn.Sequential(*temporal_embedder_layers)
        
        spatial_embedder_layers = [nn.Linear(pos_dim, spatial_num_hidden[0])]
        for i in range(1, len(spatial_num_hidden)):
            spatial_embedder_layers.extend([nn.GELU(), nn.Linear(spatial_num_hidden[i-1], spatial_num_hidden[i])])
        self.spatial_embedder = nn.Sequential(*spatial_embedder_layers)
        
        self.temporal_encoder_layer = TransformerEncoderLayer(d_model=hidden_dim, 
                                                              nhead=temporal_num_heads,
                                                              dim_feedforward=hidden_dim * 4,
                                                              dropout=dropout_prob,
                                                              activation="gelu",
                                                              batch_first=True)

        self.spatial_encoder_1 = TransformerModel(ninp=hidden_dim, nhead=spatial_num_heads, nhid=spatial_attn_num_hidden, nlayers=spatial_num_layers, dropout=dropout_prob)
        self.spatial_encoder_2 = TransformerModel(ninp=hidden_dim, nhead=spatial_num_heads, nhid=spatial_attn_num_hidden, nlayers=spatial_num_layers, dropout=dropout_prob)
        
        self.temporal_encoder_1 = TransformerEncoder(self.temporal_encoder_layer, num_layers=temporal_num_layers)
        self.temporal_encoder_2 = TransformerEncoder(self.temporal_encoder_layer, num_layers=temporal_num_layers)
        
        self.fusion_layer = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
        self.relu = nn.ReLU()
        self.dropout_in = nn.Dropout(self.dropout_prob)

    def encode(self, x_obs, mask, static_metadata, nei_list):
        """Fuse temporal waveform features and graph-aware spatial features into node embeddings.

        Args:
            x_obs: Observed waveforms tensor of shape (N, T, C)
            mask: Binary indicator tensor of shape (N, 1) or (N, T, 1)
            static_metadata: Static attributes tensor of shape (N, pos_dim)
            nei_list: Neighbor index tensor for spatial attention graph connectivity
        Returns:
            final_latent_embeddings: Tensor of shape (N, hidden_dim) matching the baseline format.
        """
        N, T, C = x_obs.shape
        
        # Broadcast node-level or channel-duplicated masks to a single (N, T, 1) channel for waveform concatenation.
        if mask.dim() == 2:
            mask = mask.unsqueeze(1).expand(-1, T, -1)
        if mask.dim() == 3 and mask.size(-1) == 3:
            mask = mask[:, :, :1]
            
        # Extract and pool temporal representations from masked waveforms.
        x_combined = torch.cat([x_obs, mask], dim=-1).transpose(1, 2)
        temporal_feats = self.temporal_tcn(x_combined).transpose(1, 2)
        
        static_metadata = static_metadata.float()
        spatial_feats = self.spatial_embedder(static_metadata) 
        
        # Run parallel spatial and temporal encoding branches before fusing modalities.
        spatial_out = self.spatial_encoder_1(spatial_feats.unsqueeze(1), nei_list)
        spatial_out = spatial_out.squeeze(1)

        temporal_out = self.temporal_encoder_1(temporal_feats)
        temporal_out = temporal_out.mean(dim=1)
        
        fusion_feat = self.fusion_layer(torch.cat((temporal_out, spatial_out), dim=-1))
        
        # Refine fused representations sequentially across spatial graph and temporal transformer blocks.
        spatial_refined = self.spatial_encoder_2(fusion_feat.unsqueeze(1), nei_list).squeeze(1)
        final_latent = self.temporal_encoder_2(spatial_refined.unsqueeze(1)).squeeze(1)
        
        final_latent_embeddings = self.output_projection(final_latent)
        
        return final_latent_embeddings

    def _edge_index_to_nei_list(self, edge_index, num_nodes):
        """Convert PyG edge indices to the dense adjacency used by STAR attention.

        Args:
            edge_index: Connectivity tensor of shape (2, E).
            num_nodes: Total number of nodes in the graph.

        Returns:
            Dense binary adjacency tensor of shape (num_nodes, num_nodes).
        """
        device = edge_index.device
        adj = torch.zeros((num_nodes, num_nodes), device=device)
        if edge_index.numel() > 0:
            adj[edge_index[0], edge_index[1]] = 1.0
            
        return adj

    def forward(self, x, pos, edge_index, mask_channel):
        """Encode waveforms and coordinates using the STAR graph transformer.

        Args:
            x: Waveforms shaped (nodes, time, components).
            pos: Static node attributes shaped (nodes, coordinate dimensions).
            edge_index: PyG connectivity tensor shaped (2, edges).
            mask_channel: Node mask shaped (nodes, 1); 1 observed, 0 target.

        Returns:
            Node representations shaped (nodes, hidden_dim).
        """
        N = x.size(0)
        
        # Convert sparse graph edges to dense adjacency and delegate to the core encoder.
        nei_list = self._edge_index_to_nei_list(edge_index, num_nodes=N)
        
        h = self.encode(
            x_obs=x, 
            mask=mask_channel, 
            static_metadata=pos, 
            nei_list=nei_list
        )
        
        return h