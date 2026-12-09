from torch import nn


class SeismicGNN(nn.Module):
    """Combine a graph encoder, a waveform decoder, and 
    optional P/S arrival and back-azimuth prediction heads."""

    def __init__(self, encoder, decoder, aux_heads=False):
        """Initialize the wrapper with encoder and decoder modules and optional auxiliary heads.

        Args:
            encoder: Graph encoder module producing node embeddings.
            decoder: Decoder module reconstructing waveforms for target nodes.
            aux_heads: Whether to construct auxiliary heads for P/S arrivals and back-azimuth.

        Returns:
            None.
        """
        super(SeismicGNN, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.aux_heads = aux_heads
        hidden_dim = encoder.hidden_dim

        # Auxiliary heads on physical targets to avoid task interference 
        # and allow separate loss weights.
        if aux_heads:
            self.head_p_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            self.head_s_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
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
        # First obtain node embeddings h
        h = self.encoder(x, pos, edge_index, mask_channel)

        # Decode node embeddings to waveforms
        waveform_out = self.decoder(
            h,
            mask_channel,
            pos=pos,
            batch=batch,
        )

        # Predict auxiliary targets if auxiliary heads are defined
        if self.aux_heads:
            p_arrival_pred = self.head_p_arrival(h).squeeze(-1)
            s_arrival_pred = self.head_s_arrival(h).squeeze(-1)
            baz_pred = self.head_baz(h)

            return {
                "waveform": waveform_out,
                "p_arrival": p_arrival_pred,
                "s_arrival": s_arrival_pred,
                "baz": baz_pred
            }
        else:
            return waveform_out