import torch
import torch.nn as nn
from neuralop.layers.gno_block import GNOBlock


class GNO_Decoder(nn.Module):
    """Decode target node embeddings into waveforms by integrating 
    observed station features via GNOBlock."""

    def __init__(
        self,
        in_channels=3,
        time_steps=500,
        hidden_dim=64,
        pos_dim=3,
        radius=1.0,
        transform_type="linear",
        use_open3d=False,
    ):
        """Initialize the GNO block and waveform output projection MLP.

        Args:
            in_channels: Number of output waveform channels.
            time_steps: Number of time steps in each decoded waveform.
            hidden_dim: Feature dimension of input node embeddings and GNO layers.
            pos_dim: Dimensionality of spatial node coordinates.
            radius: Neighbor search radius passed to GNOBlock.
            transform_type: Kernel transformation type used by GNOBlock.
            use_open3d: Whether to enable Open3D neighbor search in GNOBlock.

        Returns:
            None.
        """
        super().__init__()
        self.time_steps = time_steps
        self.in_channels = in_channels

        self.gno = GNOBlock(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            coord_dim=pos_dim,
            radius=radius,
            transform_type=transform_type,
            use_open3d_neighbor_search=use_open3d,
        )

        # Concatenate target embeddings and GNO integral (2 * hidden_dim) 
        # before projecting to time_steps * in_channels.
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, time_steps * in_channels),
        )

    def forward(self, h, mask_channel, pos=None, batch=None):
        """Predict waveforms at masked target nodes by 
        integrating features from observed nodes per graph.

        Args:
            h: Node latent embeddings with shape (N, hidden_dim).
            mask_channel: (N, 1), with 1 for observed stations and 0 for targets.
            pos: Node coordinates with shape (N, pos_dim).
            batch: Optional graph index for each node, used by PyG batches.

        Returns:
            Reconstructed waveforms with shape (num_targets, time_steps, in_channels),
            or (time_steps, in_channels) for a single target.
        """
        if pos is None:
            raise ValueError("GNO_Decoder requires node coordinates.")
        if h.ndim != 2 or pos.ndim != 2 or h.size(0) != pos.size(0):
            raise ValueError("h and pos must be rank-2 tensors with the same node count.")
        if mask_channel.numel() != h.size(0):
            raise ValueError("mask_channel must contain exactly one value per node.")

        observed = mask_channel.reshape(-1) == 1
        target_indices = torch.where(~observed)[0]
        if target_indices.numel() == 0:
            raise ValueError("No masked target nodes found in mask_channel.")

        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        elif batch.ndim != 1 or batch.numel() != h.size(0):
            raise ValueError("batch must contain exactly one graph index per node.")

        source_indices = torch.where(observed)[0]
        graph_outputs = []
        graph_target_indices = []

        # Process each graph separately so spatial integration stays within the same event/graph.
        for graph_id in torch.unique(batch[target_indices], sorted=True):
            graph_targets = target_indices[batch[target_indices] == graph_id]
            graph_sources = source_indices[batch[source_indices] == graph_id]
            if graph_sources.numel() == 0:
                raise ValueError(
                    f"Graph {graph_id.item()} has target nodes but no observed stations."
                )

            y_coords = pos[graph_sources]
            x_coords = pos[graph_targets]
            f_y = h[graph_sources]

            # Integrate observed source embeddings over neighbors 
            # within radius of each target coordinate.
            integral = self.gno(y=y_coords, x=x_coords, f_y=f_y)

            # Fuse each target's own embeddings with its integrated 
            # neighborhood representation before decoding.
            query_features = h[graph_targets]
            decoded = self.output_projection(
                torch.cat((query_features, integral), dim=-1)
            )
            graph_outputs.append(decoded)
            graph_target_indices.append(graph_targets)

        # Restore original target node ordering across concatenated per-graph predictions.
        target_order = torch.argsort(torch.cat(graph_target_indices))
        out = torch.cat(graph_outputs)[target_order]
        out = out.reshape(-1, self.time_steps, self.in_channels)
        if out.size(0) == 1:
            out = out.squeeze(0)
        return out