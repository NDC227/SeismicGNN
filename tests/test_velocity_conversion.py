import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch_geometric.data import Data

from data_processing.convert_to_velocity import _orientation_matrix
from data_processing.data_utils import apply_node_masking


class VelocityConversionTests(unittest.TestCase):
    """Verify coordinate orientation conversion and node masking behavior on graph data."""

    def test_channel_orientation_matrix_round_trips_enu_components(self):
        """
        Verify that projecting ENU vectors onto channel axes and solving back 
        recovers the original coordinates.
        """
        channels = [
            SimpleNamespace(azimuth=335.5, dip=0.0),
            SimpleNamespace(azimuth=65.5, dip=0.0),
            SimpleNamespace(azimuth=0.0, dip=-90.0),
        ]
        orientation = _orientation_matrix(channels)
        enu = np.array(
            [
                [1.0, -2.0, 0.5],
                [3.0, 0.25, -1.5],
                [-0.5, 2.0, 4.0],
            ]
        )

        # Project ENU components into sensor space and invert the linear transform 
        # to check round-trip accuracy.
        sensor_axes = orientation @ enu
        reconstructed_enu = np.linalg.solve(orientation, sensor_axes)

        np.testing.assert_allclose(reconstructed_enu, enu, atol=1e-12)

    def test_apply_node_masking_preserves_supplied_target_mask(self):
        """
        Verify that node masking keeps a provided target mask, saves targets, 
        and zeroes only masked nodes.
        """
        data = Data(x=torch.arange(24, dtype=torch.float32).reshape(4, 2, 3))
        target_mask = torch.tensor([False, True, False, False])
        original_x = data.x.clone()

        masked = apply_node_masking(
            data,
            num_mask=1,
            target_mask=target_mask,
        )

        # Confirm the target mask is unchanged, masked features move to y, 
        # and unmasked nodes stay intact.
        self.assertTrue(torch.equal(masked.target_mask, target_mask))
        self.assertTrue(torch.equal(masked.y, original_x[1]))
        self.assertTrue(torch.equal(masked.x[1], torch.zeros_like(masked.x[1])))
        self.assertTrue(torch.equal(masked.x[[0, 2, 3]], original_x[[0, 2, 3]]))


if __name__ == "__main__":
    unittest.main()
