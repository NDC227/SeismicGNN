import unittest
import numpy as np
import pandas as pd
import torch

from data_processing.data_utils import (
    align_arrival_times,
    align_waveforms_to_reference,
)
from src.train import _masked_finite_mse


class OriginAlignmentTests(unittest.TestCase):
    def test_waveforms_are_cropped_or_padded_at_origin(self):
        wave = np.arange(6, dtype=np.float32).reshape(6, 1)

        aligned = align_waveforms_to_reference(
            [wave, wave],
            [-0.02, 0.02],
            window_samples=6,
            sample_rate_hz=100.0,
        )

        np.testing.assert_array_equal(aligned[0, :, 0], [2, 3, 4, 5, 0, 0])
        np.testing.assert_array_equal(aligned[1, :, 0], [0, 0, 0, 1, 2, 3])

    def test_phase_picks_shift_with_origin_and_mask_out_of_window(self):
        row = pd.Series(
            {
                "p_arrival_sample": [100, 5900],
                "s_arrival_sample": [200, 5000],
                "time_offsets_from_origin": [
                    pd.Timedelta(seconds=-0.5),
                    pd.Timedelta(seconds=2),
                ],
            }
        )

        aligned = align_arrival_times(row)

        np.testing.assert_allclose(
            aligned["p_arrival_aligned"], [50, np.nan], equal_nan=True
        )
        np.testing.assert_array_equal(aligned["s_arrival_aligned"], [150, 5200])

    def test_auxiliary_loss_ignores_missing_phase_labels(self):
        prediction = torch.tensor([0.0, 100.0])
        target = torch.tensor([1.0, float("nan")])
        mask = torch.tensor([True, True])

        loss = _masked_finite_mse(prediction, target, mask)

        self.assertEqual(loss.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
