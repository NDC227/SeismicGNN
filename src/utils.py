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
    """Standardize waveform amplitudes per station and node coordinates across the graph in place.

    Args:
        data: PyG graph object with ``x`` of shape (nodes, time, channels) 
              and ``pos`` of shape (nodes, coordinate dimensions).
        eps: Small positive constant added to standard deviations to prevent division by zero.

    Returns:
        The modified graph object with normalized ``x`` and ``pos`` tensors.
    """
    # Standardize each station and channel independently across the time dimension.
    mean_x = data.x.mean(dim=1, keepdim=True)
    std_x = data.x.std(dim=1, keepdim=True)
    data.x = (data.x - mean_x) / (std_x + eps)

    # Standardize each coordinate axis across all nodes in the graph.
    mean_pos = data.pos.mean(dim=0, keepdim=True)
    std_pos = data.pos.std(dim=0, keepdim=True)
    data.pos = (data.pos - mean_pos) / (std_pos + eps)

    return data

def apply_node_masking(data, mask_ratio=0.25):
    """Randomly mask a subset of graph nodes as prediction targets 
    and create a binary mask channel.

    Args:
        data: PyG Data or Batch object containing waveform tensor ``x`` 
              of shape (nodes, time, channels).
        mask_ratio: Fraction of nodes to select as masked targets.

    Returns:
        A tuple of (x_masked, target_mask, mask_channel) containing 
        zeroed target waveforms, a boolean target mask, 
        and an observed-node indicator channel.
    """
    num_nodes = data.x.size(0)
    num_masked = max(1, int(num_nodes * mask_ratio))

    # Sample a random subset of nodes so target stations vary across iterations.
    perm = torch.randperm(num_nodes, device=data.x.device)
    masked_indices = perm[:num_masked]

    target_mask = torch.zeros(num_nodes, dtype=torch.bool, device=data.x.device)
    target_mask[masked_indices] = True

    # Hide ground-truth waveforms on target nodes so the model must infer them from neighbors.
    x_masked = data.x.clone()
    x_masked[target_mask] = 0.0

    mask_channel = (~target_mask).float().unsqueeze(-1)

    return x_masked, target_mask, mask_channel

def build_model(args, time_steps, in_channels, hidden_dim, pos_dim, device):
    """Instantiate the requested encoder-decoder architecture wrapped in 
    ``SeismicGNN`` along with its checkpoint path.

    Args:
        args: Configuration namespace specifying ``model_type`` and ``use_aux``.
        time_steps: Number of time samples per station waveform.
        in_channels: Number of input waveform channels.
        hidden_dim: Hidden feature dimensionality used by the encoder and decoder.
        pos_dim: Dimensionality of spatial node coordinates.
        device: Target device for placing the constructed model.

    Returns:
        A tuple of (model, save_path, is_aux_model) containing the initialized ``SeismicGNN``, 
        default checkpoint path, and auxiliary-head flag.
    """
    is_aux_model = args.use_aux
    aux_extension = "aux_" if is_aux_model else ""

    # Select encoder and decoder variants corresponding to the requested 
    # ablation/model configuration.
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
    """Compute the mean Pearson correlation between smoothed amplitude envelopes 
    of predicted and target waveforms.

    Args:
        pred: Predicted waveform tensor with time along the last dimension.
        target: Ground-truth waveform tensor matching ``pred``.
        corr_window: Smoothing window length used to extract amplitude envelopes.

    Returns:
        Mean envelope correlation across traces with non-trivial variance, 
        or ``0.0`` if no trace varies.
    """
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

    # Compute Pearson correlation over time from centered smoothed envelopes.
    pred_centered = pred_corr_env - pred_corr_env.mean(dim=-1, keepdim=True)
    true_centered = true_corr_env - true_corr_env.mean(dim=-1, keepdim=True)
    pred_var = pred_centered.square().sum(dim=-1)
    true_var = true_centered.square().sum(dim=-1)
    covariance = (pred_centered * true_centered).sum(dim=-1)
    denominator = torch.sqrt(pred_var * true_var).clamp_min(1e-8)
    correlation = (covariance / denominator).clamp(-1.0, 1.0)

    # Exclude flat/constant envelopes where correlation is undefined
    valid_traces = (pred_var > 1e-8) | (true_var > 1e-8)
    if valid_traces.any():
        envelope_correlation = (correlation[valid_traces]).mean()
    else:
        envelope_correlation = 0.0
    return envelope_correlation

def plot_loss_curves(history, output_path):
    """Save a two-panel figure comparing total training/validation loss 
    and individual validation loss components over epochs.

    Args:
        history: Dictionary containing epoch-wise lists for 
                 ``train_loss``, ``val_time_loss``, ``val_freq_loss``, and ``val_env_loss``.
        output_path: Destination file path where the generated plot image is saved.

    Returns:
        None.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    # Plot total training loss against summed validation components in the left panel.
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

    # Plot each validation loss term separately in the right panel to diagnose component behavior.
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