import unittest

import torch

import common  # noqa: F401  (sets sys.path)
from lib.models.temporal import TemporalAttention

B, T, V, C = 2, 6, 5, 64


class TemporalAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = TemporalAttention(dim=C, hidden_dim=32, heads=4, max_len=16).eval()
        self.x = torch.randn(B * T, V, C)

    def randomise_output_layer(self):
        torch.nn.init.normal_(self.m.proj_out.weight, std=0.1)

    def test_identity_at_init(self):
        self.assertEqual(float(self.m.proj_out.weight.abs().sum() + self.m.proj_out.bias.abs().sum()), 0.0)
        out = self.m(self.x, T)
        self.assertEqual(out.shape, self.x.shape)
        self.assertTrue(torch.equal(out, self.x))

    def test_passthrough_when_single_frame_or_disabled(self):
        self.randomise_output_layer()
        self.assertIs(self.m(self.x, 1), self.x)
        self.assertIs(self.m(self.x, None), self.x)
        self.m.enable = False
        self.assertIs(self.m(self.x, T), self.x)

    def test_mixes_only_along_time(self):
        """Changing one frame of (sequence 0, view 0) changes all frames of that sequence and view, nothing else."""
        self.randomise_output_layer()
        x2 = self.x.clone()
        x2[0, 0] += torch.randn(C)                        # (b=0, t=0, v=0)
        diff = (self.m(x2, T) - self.m(self.x, T)).abs().amax(-1).reshape(B, T, V)
        self.assertTrue((diff[0, :, 0] > 1e-6).all())
        diff[0, :, 0] = 0
        self.assertEqual(float(diff.max()), 0.0)

    def test_sees_past_and_future(self):
        self.randomise_output_layer()
        x2 = self.x.clone()
        x2[T - 1, 0] += torch.randn(C)                    # last frame of sequence 0
        diff = (self.m(x2, T) - self.m(self.x, T)).abs().amax(-1).reshape(B, T, V)
        self.assertGreater(float(diff[0, 0, 0]), 1e-6)    # the first frame changed too

    def test_gradients_reach_all_parameters(self):
        self.randomise_output_layer()
        self.m(self.x, T).sum().backward()
        for n, p in self.m.named_parameters():
            self.assertIsNotNone(p.grad, n)

    def test_too_long_sequence_is_rejected(self):
        with self.assertRaises(AssertionError):
            self.m(torch.randn(17, V, C), 17)


if __name__ == '__main__':
    unittest.main()
