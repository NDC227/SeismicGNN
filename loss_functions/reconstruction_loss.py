import torch
import torch.nn as nn
import torch.nn.functional as F

class ReconstructionLoss(nn.Module):
    """Compute a composite waveform reconstruction loss from time-domain, 
    log-STFT spectral, and amplitude envelope terms."""

    def __init__(self, time_weight=1, 
                       spectral_weight=0.5, 
                       envelope_weight=0.2, 
                       n_fft=64, 
                       hop_length=16):
        """Initialize component weights and STFT window parameters.

        Args:
            time_weight: Weight applied to the time-domain loss.
            spectral_weight: Weight applied to the log-STFT magnitude loss.
            envelope_weight: Weight applied to the amplitude envelope loss.
            n_fft: FFT window size for the STFT computation.
            hop_length: Step size between consecutive STFT frames.

        Returns:
            None.
        """
        super(ReconstructionLoss, self).__init__()
        self.time_weight = time_weight
        self.spectral_weight = spectral_weight
        self.envelope_weight = envelope_weight
        self.n_fft = n_fft
        self.hop_length = hop_length

    def calc_loss_components(self, pred, target):
        """Compute unweighted time-domain, log-STFT magnitude, 
        and amplitude envelope losses.

        Args:
            pred: Predicted waveforms of shape (targets, time, channels).
            target: Ground-truth waveforms of shape (targets, time, channels).

        Returns:
            A tuple of (time_loss, spectral_loss, env_loss) scalar tensors.
        """
        # Calculate time loss
        time_loss = F.smooth_l1_loss(pred, target)

        # Calculate frequency loss
        # Merge targets and channels into the batch dimension so 
        # 1D STFT and pooling operate per channel trace.
        pred_flat = pred.transpose(1, 2).reshape(-1, pred.size(1))
        true_flat = target.transpose(1, 2).reshape(-1, target.size(1))
        
        stft_pred = torch.stft(pred_flat, n_fft=self.n_fft, 
                               hop_length=self.hop_length, return_complex=True)
        stft_true = torch.stft(true_flat, n_fft=self.n_fft, 
                               hop_length=self.hop_length, return_complex=True)
        
        mag_pred = torch.abs(stft_pred)
        mag_true = torch.abs(stft_true)
        
        # Add a small epsilon before log compression so 
        # low-energy/high-frequency bins are not drowned out.
        log_mag_pred = torch.log(mag_pred + 1e-5)
        log_mag_true = torch.log(mag_true + 1e-5)
        spectral_loss = F.l1_loss(log_mag_pred, log_mag_true)

        # Calculate envelope loss
        kernel_size = 33
        pad = kernel_size // 2
        
        pred_env = F.avg_pool1d(torch.abs(pred_flat).unsqueeze(1), 
                                kernel_size=kernel_size, 
                                stride=1, 
                                padding=pad).squeeze(1)
        true_env = F.avg_pool1d(torch.abs(true_flat).unsqueeze(1), 
                                kernel_size=kernel_size, 
                                stride=1, 
                                padding=pad).squeeze(1)
        
        env_loss = F.l1_loss(pred_env, true_env)

        return time_loss, spectral_loss, env_loss

    def forward(self, pred, target):
        """Evaluate the weighted sum of waveform reconstruction loss components.

        Args:
            pred: Predicted waveforms of shape (targets, time, channels) or (time, channels).
            target: Ground-truth waveforms of shape (targets, time, channels) or (time, channels).

        Returns:
            Scalar tensor representing the weighted total reconstruction loss.
        """
        if pred.ndim == 2:
            pred = pred.unsqueeze(0)
        if target.ndim == 2:
            target = target.unsqueeze(0)
            
        # Return a zero tensor with gradient tracking so empty batches do not break autograd.
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        time_loss, spectral_loss, env_loss = self.calc_loss_components(pred, target)
        
        total_loss = self.time_weight * time_loss + self.spectral_weight * spectral_loss \
            + self.envelope_weight * env_loss

        return total_loss
