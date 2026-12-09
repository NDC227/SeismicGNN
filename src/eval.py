import argparse
import torch
import torch.nn.functional as F

from src.utils import build_model, calc_env_correlation
from loss_functions.reconstruction_loss import ReconstructionLoss


def evaluate(args):
    """Run model evaluation over the test dataset and print summary reconstruction metrics.

    Args:
        args: List of arguments from command-line as parsed by parse_args()
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Evaluating Model: {args.model_type.upper()}")

    # Load test graphs and infer tensor dimensions from the first sample.
    test_data_list = torch.load(args.test_data_path, weights_only=False)
    print(f"Loaded {len(test_data_list)} test graphs from {args.test_data_path}")

    sample_0 = test_data_list[0]
    time_steps = sample_0.x.size(1)
    in_channels = sample_0.x.size(2)
    pos_dim = sample_0.pos.size(-1)

    # Build the model, load trained weights, and initialize the loss calculator.
    model, model_save_path, is_aux_model = build_model(
        args, time_steps, in_channels, 256, pos_dim, device
    )

    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=False))
    model.eval()
    print("Model weights loaded successfully.\n")

    recon_loss = ReconstructionLoss(time_weight=1.0,
                                   spectral_weight=0.2,
                                   envelope_weight=1.0,
                                   n_fft=256,
                                   hop_length=64)

    all_time_loss, all_spectral_loss, all_env_loss = [], [], []
    all_env_correlation = []

    # Compute reconstruction losses and envelope correlations across all non-empty masked graphs.
    with torch.no_grad():
        for idx, data in enumerate(test_data_list):
            data = data.to(device)

            x_masked = data.x
            target_mask = data.target_mask.bool()
            mask_channel = data.mask_channel

            if not target_mask.any():
                continue

            target_indices = torch.where(target_mask)[0]

            outputs = model(x_masked, data.pos, data.edge_index, mask_channel)

            if isinstance(outputs, dict):
                pred_targets = outputs["waveform"]
            else:
                pred_targets = outputs

            true_targets = data.y

            if pred_targets.ndim == 2:
                pred_targets = pred_targets.unsqueeze(0)
            if true_targets.ndim == 2:
                true_targets = true_targets.unsqueeze(0)

            time_loss, spectral_loss, env_loss = recon_loss.calc_loss_components(pred_targets, true_targets)
            all_time_loss.append(time_loss.item())
            all_spectral_loss.append(spectral_loss.item())
            all_env_loss.append(env_loss.item())

            pred_flat = pred_targets.transpose(1, 2).reshape(-1, pred_targets.size(1))
            true_flat = true_targets.transpose(1, 2).reshape(-1, true_targets.size(1))

            envelope_correlation = calc_env_correlation(pred_flat, true_flat)
            all_env_correlation.append(envelope_correlation)

    print("Average time loss:", f"{torch.tensor(all_time_loss).mean():.4f} ± {torch.tensor(all_time_loss).std():.4f}")
    print("Average spectral loss:", f"{torch.tensor(all_spectral_loss).mean():.4f} ± {torch.tensor(all_spectral_loss).std():.4f}")
    print("Average envelope loss:", f"{torch.tensor(all_env_loss).mean():.4f} ± {torch.tensor(all_env_loss).std():.4f}")
    print("Average envelope loss:", f"{torch.tensor(all_env_correlation).mean():.4f} ± {torch.tensor(all_env_correlation).std():.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Seismic GNN Metrics on Test Set")
    parser.add_argument("--model_type", type=str, default="baseline", choices=["baseline", "star_only", "gno_only", "star_gno"])
    parser.add_argument("--use_aux", action="store_true", default=False)
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained .pth model weights.")
    parser.add_argument("--test_data_path", type=str, default="data/test_seismic_graphs_processed.pt", help="Path to test dataset.")
    parser.add_argument("--mask_ratio", type=float, default=0.25, help="Ratio of nodes to mask for evaluation.")
    parser.add_argument("--sampling_rate", type=float, default=100.0, help="Sampling frequency in Hz (default: 100 Hz).")
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()