import unittest

from loss_functions.reconstruction_loss import ReconstructionLoss


class ReconstructionLossTests(unittest.TestCase):
    def test_eval_retains_torch_module_eval_behavior(self):
        criterion = ReconstructionLoss()

        result = criterion.eval()

        self.assertIs(result, criterion)
        self.assertFalse(criterion.training)


if __name__ == "__main__":
    unittest.main()
