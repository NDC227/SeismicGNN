import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from models.baseline_model import (
    BaselineEncoder,
    BaselineDecoder
)
from models.seismic_gnn import SeismicGNN
from models.gno_decoder import GNO_Decoder
from models.star_encoder import (
    STAREncoder
)

def normalize_data(data, eps=1e-8):
    """
    Normalize each station waveform and the graph coordinates in place.

    Waveforms are standardized independently per station and channel over time;
    positions are standardized per coordinate over nodes.

    Args:
        data: PyG graph with ``x`` shaped (nodes, time, channels) and ``pos``
            shaped (nodes, coordinate dimensions).
        eps: Positive denominator offset to avoid division by zero.

    Returns:
        The same graph object with normalized ``x`` and ``pos`` tensors.
    """
    # 1. Normalize waveforms per station across time (mean=0, std=1)
    mean_x = data.x.mean(dim=1, keepdim=True)  # Shape: (N, 1, C)
    std_x = data.x.std(dim=1, keepdim=True)    # Shape: (N, 1, C)
    data.x = (data.x - mean_x) / (std_x + eps)
    
    # 2. Normalize spatial position coordinates to zero mean and unit variance
    mean_pos = data.pos.mean(dim=0, keepdim=True)  # Shape: (1, 3)
    std_pos = data.pos.std(dim=0, keepdim=True)    # Shape: (1, 3)
    data.pos = (data.pos - mean_pos) / (std_pos + eps)
    
    return data

def apply_node_masking(data, mask_ratio=0.25):
    """
    Randomly selects target nodes to mask in a PyG Data / Batch object.
    
    Args:
        data: PyG Data or Batch object with data.x shape (N, T, C) and data.pos (N, 3)
        mask_ratio: Fraction of nodes to mask as targets (default: 0.25)
        
    Returns:
        x_masked: Input waveform tensor with masked nodes zeroed out (N, T, C)
        target_mask: Boolean tensor (N,) where True indicates a masked target station
        mask_channel: Binary indicator feature channel (N, 1) appended to inputs
    """
    num_nodes = data.x.size(0)
    num_masked = max(1, int(num_nodes * mask_ratio))
    
    # Randomly select node indices to mask
    perm = torch.randperm(num_nodes, device=data.x.device)
    masked_indices = perm[:num_masked]
    
    target_mask = torch.zeros(num_nodes, dtype=torch.bool, device=data.x.device)
    target_mask[masked_indices] = True
    
    # Zero out waveform signals at masked target nodes
    x_masked = data.x.clone()
    x_masked[target_mask] = 0.0
    
    # Binary mask channel indicating observed (1.0) vs target (0.0)
    mask_channel = (~target_mask).float().unsqueeze(-1)  # Shape: (N, 1)
    
    return x_masked, target_mask, mask_channel

def build_model(args, time_steps, in_channels, hidden_dim, pos_dim, device):
    """Construct an encoder/decoder pair and wrap it as a ``SeismicGNN``.

    Args:
        args: Namespace with ``model_type`` (``baseline``, ``star_only``,
            ``gno_only``, or ``star_gno``) and ``use_aux``. The latter must
            match the checkpoint architecture when loading saved weights.
        time_steps: Number of waveform samples per station.
        in_channels: Waveform components per sample.
        hidden_dim: Shared node embedding width.
        pos_dim: Number of coordinate features per station.
        device: Torch device on which to place the model.

    Returns:
        A tuple of the initialized model, its default checkpoint path, and the
        auxiliary-head flag.

    Raises:
        ValueError: If ``args.model_type`` is not supported.
    """
    is_aux_model = args.use_aux
    aux_extension = "aux_" if is_aux_model else ""

    if args.model_type == "baseline":
        encoder = BaselineEncoder(in_channels=in_channels,
                                  time_steps=time_steps,
                                  hidden_dim=hidden_dim,
                                  pos_dim=pos_dim)
        decoder = BaselineDecoder(in_channels=in_channels,
                                      time_steps=time_steps,
                                      hidden_dim=hidden_dim)
    elif args.model_type == "star_only":
        encoder = STAREncoder(in_channels, time_steps, hidden_dim=hidden_dim, pos_dim=pos_dim)
        decoder = BaselineDecoder(in_channels, time_steps, hidden_dim=hidden_dim) 
    elif args.model_type == "gno_only":
        encoder = BaselineEncoder(in_channels, time_steps, hidden_dim=hidden_dim, pos_dim=pos_dim)
        decoder = GNO_Decoder(
            in_channels=in_channels,
            time_steps=time_steps,
            hidden_dim=hidden_dim,
            pos_dim=pos_dim,
        )
    elif args.model_type == "star_gno":
        encoder = STAREncoder(in_channels, time_steps, hidden_dim=hidden_dim, pos_dim=pos_dim)
        decoder = GNO_Decoder(
            in_channels=in_channels,
            time_steps=time_steps,
            hidden_dim=hidden_dim,
            pos_dim=pos_dim,
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    model = SeismicGNN(encoder, decoder, aux_heads=is_aux_model).to(device)
    save_path = f"trained_models/overfit_{args.model_type}_{aux_extension}model.pth"

    print("encoder num params", sum(p.numel() for p in encoder.parameters()))
    print("decoder num params", sum(p.numel() for p in decoder.parameters()))
    print("total num params", sum(p.numel() for p in model.parameters()))

    return model, save_path, is_aux_model

def calc_env_correlation(pred, target, corr_window=101):
    pred_corr_env = F.avg_pool1d(
        torch.abs(pred).unsqueeze(1),
        kernel_size=corr_window,
        stride=1,
        padding=corr_window // 2,
    ).squeeze(1)
    true_corr_env = F.avg_pool1d(
        torch.abs(target).unsqueeze(1),
        kernel_size=corr_window,
        stride=1,
        padding=corr_window // 2,
    ).squeeze(1)
    pred_centered = pred_corr_env - pred_corr_env.mean(dim=-1, keepdim=True)
    true_centered = true_corr_env - true_corr_env.mean(dim=-1, keepdim=True)
    pred_var = pred_centered.square().sum(dim=-1)
    true_var = true_centered.square().sum(dim=-1)
    covariance = (pred_centered * true_centered).sum(dim=-1)
    denominator = torch.sqrt(pred_var * true_var).clamp_min(1e-8)
    correlation = (covariance / denominator).clamp(-1.0, 1.0)

    # Correlation is undefined for two constant envelopes; they provide no
    # correlation signal and should not add a penalty.
    valid_traces = (pred_var > 1e-8) | (true_var > 1e-8)
    if valid_traces.any():
        envelope_correlation = (correlation[valid_traces]).mean()
    else:
        envelope_correlation = 0.0
    return envelope_correlation

def plot_loss_curves(history, output_path):
    """Plots training loss and the three validation loss components side by side."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    # Panel 1: Train vs. Total Validation Loss
    val_total = [
        t + f + e
        for t, f, e in zip(
            history["val_time_loss"],
            history["val_freq_loss"],
            history["val_env_loss"],
        )
    ]
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, val_total, label="Val Loss (Time + Freq + Env)", linewidth=1.8)
    axes[0].set_title("Train vs. Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Validation Loss Components
    axes[1].plot(epochs, history["val_time_loss"], label="Val Time Loss", linewidth=1.8)
    axes[1].plot(epochs, history["val_freq_loss"], label="Val Freq Loss", linewidth=1.8)
    axes[1].plot(epochs, history["val_env_loss"], label="Val Env Loss", linewidth=1.8)
    axes[1].set_title("Validation Loss Components")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Component Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved loss curves to {output_path}")