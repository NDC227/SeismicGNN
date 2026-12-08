from torch import nn


class SeismicGNN(nn.Module):
    """Compose a node encoder and masked-waveform decoder.

    The mask convention is 1 for observed stations and 0 for targets. When
    ``aux_heads`` is enabled, the model also predicts P/S arrival times and
    two-component back-azimuth values for every node.
    """
    def __init__(self, encoder, decoder, aux_heads=False):
        super(SeismicGNN, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.aux_heads = aux_heads
        hidden_dim = encoder.hidden_dim

        if aux_heads:
            self.head_p_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            
            # 2. S-Wave Arrival Head (predicts scalar sample index / normalized time)
            self.head_s_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            
            # 3. Back-Azimuth Head (predicts 2D continuous [sin(rad), cos(rad)] vector)
            self.head_baz = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 2)
            )

    def forward(self, x, pos, edge_index, mask_channel, batch=None):
        """Encode a graph and decode its masked station waveform(s).

        Args:
            x: Node waveforms, shape (nodes, time, components).
            pos: Node coordinates, shape (nodes, coordinate dimensions).
            edge_index: PyG connectivity tensor, shape (2, edges).
            mask_channel: Node mask, shape (nodes, 1); 1 observed, 0 target.
            batch: Optional PyG graph ID per node, required by batched GNO use.

        Returns:
            Waveform tensor for target nodes, or a dict containing ``waveform``,
            ``p_arrival``, ``s_arrival``, and ``baz`` when auxiliary heads exist.
        """
        # 1. Get node latent representations (Shape: N, hidden_dim)
        h = self.encoder(x, pos, edge_index, mask_channel)
        
        # 2. Reconstruct waveform for masked target nodes.
        #    All decoders receive a common interface; coordinate-aware decoders
        #    additionally use pos and batch.
        waveform_out = self.decoder(
            h,
            mask_channel,
            pos=pos,
            batch=batch,
        )

        if self.aux_heads:
            # 3. Predict auxiliary targets across all nodes (or filter to target/observed nodes as needed)
            p_arrival_pred = self.head_p_arrival(h).squeeze(-1)  # Shape: (N,)
            s_arrival_pred = self.head_s_arrival(h).squeeze(-1)  # Shape: (N,)
            baz_pred = self.head_baz(h)                          # Shape: (N, 2)
            
            return {
                "waveform": waveform_out,
                "p_arrival": p_arrival_pred,
                "s_arrival": s_arrival_pred,
                "baz": baz_pred
            }
        else:
            return waveform_out