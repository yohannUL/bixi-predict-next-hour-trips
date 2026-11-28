import unittest


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for model tests")
class RNNBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rnn_baseline import (
            BixiRNN,
            RNNConfig,
            predictions_to_counts,
            transform_inputs,
            transform_targets,
        )

        cls.BixiRNN = BixiRNN
        cls.RNNConfig = RNNConfig
        cls.predictions_to_counts = staticmethod(predictions_to_counts)
        cls.transform_inputs = staticmethod(transform_inputs)
        cls.transform_targets = staticmethod(transform_targets)

    def test_model_returns_two_count_predictions_per_sample(self):
        model = self.BixiRNN(input_size=7, config=self.RNNConfig(hidden_size=8))
        output = model(torch.zeros(3, 24, 7))

        self.assertEqual(tuple(output.shape), (3, 2))
        self.assertEqual(model.rnn.num_layers, 1)

    def test_model_supports_two_recurrent_layers(self):
        model = self.BixiRNN(
            input_size=7,
            config=self.RNNConfig(hidden_size=8, num_layers=2, dropout=0.1),
        )
        output = model(torch.zeros(3, 6, 7))

        self.assertEqual(tuple(output.shape), (3, 2))
        self.assertEqual(model.rnn.num_layers, 2)
        self.assertEqual(model.rnn.dropout, 0.1)

    def test_config_rejects_invalid_layer_count_and_dropout(self):
        with self.assertRaisesRegex(ValueError, "num_layers"):
            self.RNNConfig(num_layers=0)
        with self.assertRaisesRegex(ValueError, "dropout"):
            self.RNNConfig(dropout=1.0)

    def test_transforms_counts_and_clamps_negative_predictions(self):
        feature_names = ("arrivees", "departs", "pluie")
        inputs = torch.tensor([[[0.0, 3.0, 1.0]]])
        transformed = self.transform_inputs(inputs, feature_names)
        torch.testing.assert_close(transformed, torch.tensor([[[0.0, torch.log1p(torch.tensor(3.0)).item(), 1.0]]]))

        targets = torch.tensor([[2.0, 4.0]])
        torch.testing.assert_close(self.transform_targets(targets), torch.log1p(targets))
        counts = self.predictions_to_counts(torch.tensor([[-1.0, torch.log1p(torch.tensor(2.0)).item()]]))
        torch.testing.assert_close(counts, torch.tensor([[0.0, 2.0]]))

    def test_rejects_invalid_model_shapes_and_negative_targets(self):
        model = self.BixiRNN(input_size=2)
        with self.assertRaisesRegex(ValueError, "batch, window, features"):
            model(torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.transform_targets(torch.tensor([[-1.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
