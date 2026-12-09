import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

from src.utils import build_model


ROOT = Path(__file__).resolve().parents[1]
DEMO_MODELS = (
    ("baseline", "baseline", False, "baseline_model.pth"),
    ("star_only", "star_only", False, "star_only_model.pth"),
    ("star_gno", "star_gno", False, "star_gno_model.pth"),
    ("star_gno_aux", "star_gno", True, "star_gno_aux_model.pth"),
)


class CommittedCheckpointTests(unittest.TestCase):
    """Verify that committed model checkpoints load cleanly and 
    produce valid predictions on sample graph data."""

    @classmethod
    def setUpClass(cls):
        """
        Load a single sample seismic graph once for all test methods in the suite.
        """
        test_graphs = ROOT / "colab_demo_data" / (
            "test_seismic_graphs_velocity_origin_processed.pt"
        )
        cls.sample = torch.load(test_graphs, map_location="cpu", weights_only=False)[0]

    def test_committed_checkpoints_load_and_predict(self):
        """
        Test loading each demo checkpoint and running inference on the sample graph.
        """
        for name, model_type, use_aux, checkpoint_name in DEMO_MODELS:
            with self.subTest(model=name):
                # Build the model architecture and load its saved checkpoint weights.
                model, _, is_aux_model = build_model(
                    SimpleNamespace(model_type=model_type, use_aux=use_aux),
                    time_steps=self.sample.x.size(1),
                    in_channels=self.sample.x.size(2),
                    hidden_dim=256,
                    pos_dim=self.sample.pos.size(-1),
                    device=torch.device("cpu"),
                )
                checkpoint = ROOT / "trained_models" / checkpoint_name
                model.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)
                )

                # Run forward inference in evaluation mode without gradient tracking.
                model.eval()
                with torch.inference_mode():
                    output = model(
                        self.sample.x,
                        self.sample.pos,
                        self.sample.edge_index,
                        self.sample.mask_channel,
                    )

                # Extract waveform predictions and validate auxiliary outputs if present.
                if is_aux_model:
                    self.assertIsInstance(output, dict)
                    self.assertTrue(
                        {"waveform", "p_arrival", "s_arrival", "baz"}.issubset(output)
                    )
                    prediction = output["waveform"]
                else:
                    self.assertIsInstance(output, torch.Tensor)
                    prediction = output

                # Check that output dimensions match expected target shapes and contain no NaNs/Infs.
                target_shape = tuple(self.sample.y.shape)
                self.assertIn(
                    tuple(prediction.shape),
                    (target_shape, (1, *target_shape)),
                )
                self.assertTrue(torch.isfinite(prediction).all().item())


if __name__ == "__main__":
    unittest.main()
