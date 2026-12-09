import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim import Adam
from tqdm import tqdm

from src.utils import build_model, plot_loss_curves
from loss_functions.reconstruction_loss import ReconstructionLoss


def _get_target_indices(mask_channel):
    """Find node indices corresponding to masked reconstruction targets.

    Args:
        mask_channel: Node mask tensor indicating observed versus target nodes.

    Returns:
        1D tensor of target node indices.
    """
    mask_1d = mask_channel.squeeze(-1)
    target_idx = torch.where(mask_1d == 0.0)[0]
    if target_idx.numel() == 0:
        target_idx = torch.where(mask_1d != 1.0)[0]
    return target_idx


def _align_target_to_pred(target, pred, batch):
    """Align waveform target tensors to match the shape of model predictions.

    Args:
        target: Reference waveform tensor from the batch.
        pred: Predicted waveform tensor produced by the model.
        batch: PyG data batch containing node features and mask metadata.

    Returns:
        Target tensor reshaped or sliced to align with ``pred``.
    """
    if target.shape == pred.shape:
        return target
    if target.numel() == pred.numel():
        return target.reshape_as(pred)
    if target.size(0) == batch.x.size(0):
        target_idx = _get_target_indices(batch.mask_channel)
        sliced = target[target_idx]
        if sliced.numel() == pred.numel():
            return sliced.reshape_as(pred)
        return sliced
    return target


def _masked_finite_mse(pred, target, mask):
    """Compute mean squared error over masked entries with finite target values.

    Args:
        pred: Predicted values tensor.
        target: Target values tensor matching ``pred``.
        mask: Boolean mask selecting valid supervision entries.

    Returns:
        Scalar MSE tensor over valid entries, or a differentiable zero tensor if none are valid.
    """
    valid_mask = mask & torch.isfinite(target)
    if not valid_mask.any():
        return pred.sum() * 0.0
    return F.mse_loss(pred[valid_mask], target[valid_mask])


def _compute_batch_loss(pred, batch, criterion, is_aux_model=False):
    """Compute the training loss for a batch, including auxiliary supervision when enabled.

    Args:
        pred: Model output tensor or dictionary of waveform and auxiliary predictions.
        batch: PyG batch containing target waveforms and optional auxiliary labels.
        criterion: Waveform reconstruction loss module.
        is_aux_model: Whether ``pred`` contains auxiliary phase and back-azimuth predictions.

    Returns:
        Scalar training loss tensor for the batch.
    """
    true_waveforms = batch.y

    # Combine waveform reconstruction loss with weighted auxiliary losses when aux heads are active.
    if is_aux_model:
        waveform_pred = pred["waveform"]
        aligned_waveforms = _align_target_to_pred(true_waveforms, waveform_pred, batch)
        assert waveform_pred.shape == aligned_waveforms.shape, (
            f"Shape mismatch: pred {waveform_pred.shape} vs target {aligned_waveforms.shape}"
        )
        loss_wave = criterion(waveform_pred, aligned_waveforms)

        obs_mask = getattr(
            batch, "obs_mask", torch.ones_like(pred["p_arrival"], dtype=torch.bool)
        )
        if obs_mask.shape != pred["p_arrival"].shape and obs_mask.numel() == pred["p_arrival"].numel():
            obs_mask = obs_mask.reshape_as(pred["p_arrival"])
        obs_mask = obs_mask.bool()

        p_target = batch.y_p_arrival_norm.reshape_as(pred["p_arrival"])
        s_target = batch.y_s_arrival_norm.reshape_as(pred["s_arrival"])
        baz_target = batch.y_baz_norm.reshape_as(pred["baz"])

        loss_p = _masked_finite_mse(pred["p_arrival"], p_target, obs_mask)
        loss_s = _masked_finite_mse(pred["s_arrival"], s_target, obs_mask)
        loss_baz = F.mse_loss(pred["baz"][obs_mask], baz_target[obs_mask])

        lambda_p, lambda_s, lambda_baz = 0.5, 0.5, 0.2
        return (
            loss_wave
            + (lambda_p * loss_p)
            + (lambda_s * loss_s)
            + (lambda_baz * loss_baz)
        )
    else: # Model has no auxiliary heads
        aligned_waveforms = _align_target_to_pred(true_waveforms, pred, batch)
        assert pred.shape == aligned_waveforms.shape, (
            f"Shape mismatch: pred {pred.shape} vs target {aligned_waveforms.shape}"
        )
        return criterion(pred, aligned_waveforms)


def train_epoch(model, loader, optimizer, criterion, device, is_aux_model=False):
    """Run one training epoch over the dataset and return the graph-averaged loss.

    Args:
        model: Neural network model to train.
        loader: DataLoader yielding batches of seismic graphs.
        optimizer: Optimizer used to update model parameters.
        criterion: Reconstruction loss module used to score predictions.
        device: Target compute device for tensors and model execution.
        is_aux_model: Whether the model outputs a dictionary with auxiliary predictions.

    Returns:
        Mean training loss per graph across the full training dataset.
    """
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader):
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(
            batch.x, batch.pos, batch.edge_index, batch.mask_channel, batch=batch.batch
        )
        loss = _compute_batch_loss(pred, batch, criterion, is_aux_model=is_aux_model)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1
        )
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device, is_aux_model=False):
    """Evaluate validation loss components without updating model weights.

    Args:
        model: Trained or checkpointed model to evaluate.
        loader: DataLoader yielding validation graph batches.
        criterion: Loss module providing ``calc_loss_components``.
        device: Target compute device for evaluation.
        is_aux_model: Whether to extract ``"waveform"`` from dictionary model outputs.

    Returns:
        Tuple of dataset-averaged (time_loss, freq_loss, env_loss) floats.
    """
    model.eval()
    total_time_loss = 0
    total_freq_loss = 0
    total_env_loss = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            pred = model(
                batch.x, batch.pos, batch.edge_index, batch.mask_channel, batch=batch.batch
            )

            if is_aux_model:
                pred = pred["waveform"]

            true_targets = batch.y.view(pred.shape)
            if pred.ndim == 2:
                pred = pred.unsqueeze(0)
            if true_targets.ndim == 2:
                true_targets = true_targets.unsqueeze(0)
            time_loss, freq_loss, env_loss = criterion.calc_loss_components(pred, true_targets)

            total_time_loss += time_loss.item() * len(batch)
            total_freq_loss += freq_loss.item() * len(batch)
            total_env_loss += env_loss.item() * len(batch)

    return total_time_loss / len(loader.dataset), total_freq_loss / len(loader.dataset), total_env_loss / len(loader.dataset)


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Seismic Wavefield Reconstruction Training")
    parser.add_argument("--model_type",
                        type=str, 
                        choices=["baseline", "star_only", "gno_only", "star_gno", "experimental"],
                        default="baseline",
                        help="Select whether to train the baseline, baseline with aux heads, or experimental model.")
    parser.add_argument("--use_aux", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--train_data_path",
        type=str,
        default="data/train_seismic_graphs_processed.pt",
    )
    parser.add_argument(
        "--val_data_path",
        type=str,
        default="data/val_seismic_graphs_processed.pt",
    )
    parser.add_argument("--checkpoint_path", type=str, default=None)
    return parser.parse_args()


def main():
    """
    Run the end-to-end training, validation, checkpointing, and loss-plotting workflow.
    """
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Training Model: {args.model_type.upper()}")
    
    # Load datasets, infer graph tensor dimensions, and initialize the model, optimizer, and loss.
    train_data = torch.load(args.train_data_path, weights_only=False)
    val_data = torch.load(args.val_data_path, weights_only=False)
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    
    sample_data = train_data[0]
    time_steps = sample_data.x.size(1)
    in_channels = sample_data.x.size(2)
    pos_dim = sample_data.pos.size(-1) if hasattr(sample_data, "pos") and sample_data.pos is not None else 3
    
    model, model_save_path, is_aux_model = build_model(
        args, time_steps, in_channels, args.hidden_dim, pos_dim, device
    )
    if args.checkpoint_path is not None:
        model_save_path = args.checkpoint_path
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = ReconstructionLoss(time_weight=1.0,
                                   spectral_weight=0.2,
                                   envelope_weight=1.0,
                                   n_fft=256,
                                   hop_length=64)
    
    history = {
        "train_loss": [],
        "val_time_loss": [],
        "val_freq_loss": [],
        "val_env_loss": [],
    }

    # Train and evaluate each epoch, saving the best checkpoint and plotting loss curves at the end.
    best_val_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        if epoch == args.epochs // 2:
            criterion = criterion
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, is_aux_model=is_aux_model)
        time_loss, freq_loss, env_loss = evaluate(model, val_loader, criterion, device, is_aux_model=is_aux_model)
        val_loss = sum([time_loss, freq_loss, env_loss])

        history["train_loss"].append(train_loss)
        history["val_time_loss"].append(time_loss)
        history["val_freq_loss"].append(freq_loss)
        history["val_env_loss"].append(env_loss)

        scheduler.step()
        
        print(f"""Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.6f} 
Val Time Loss: {time_loss:.6f} | Val Freq Loss: {freq_loss:.6f} | Val Env Loss: {env_loss:.6f}""")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"  --> Saved new best checkpoint to {model_save_path}")

    plot_path = Path(model_save_path).with_suffix(".png")
    plot_loss_curves(history, plot_path)


if __name__ == "__main__":
    main()