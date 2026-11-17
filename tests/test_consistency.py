import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from consistency import compute_consistency


class ConsistencyTests(unittest.TestCase):
    def test_true_label_weight_and_batch_mean(self):
        clean = torch.tensor([[0., 5.], [5., 0.]], requires_grad=True)
        dirty = torch.zeros((2, 2), requires_grad=True)
        labels = torch.tensor([0, 0])
        result = compute_consistency(clean, dirty, labels, reliable=True)
        p = clean.detach().softmax(1)
        expected = (p[:, 0] * F.kl_div(dirty.log_softmax(1), p, reduction='none').sum(1)).mean()
        torch.testing.assert_close(result['global_kl'], expected)
        self.assertLess(result['reliability'][0].item(), .01)
        result['global_kl'].backward()
        self.assertIsNone(clean.grad)
        self.assertGreater(dirty.grad.norm().item(), 0)
        self.assertFalse(result['reliability'].requires_grad)

    def test_visible_patch_per_image_then_batch_mean(self):
        clean = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]]], requires_grad=True)
        dirty = torch.tensor([[[0., 1.], [-1., 0.]], [[1., 0.], [0., 1.]]], requires_grad=True)
        mask = torch.tensor([[[0., 1.]], [[0., .5]]])
        result = compute_consistency(torch.zeros(2, 2), torch.zeros(2, 2), torch.tensor([0, 1]),
                                     clean_tokens=clean, dirty_tokens=dirty, influence=mask, patch_size=1)
        # image1:1; image2:(0+.5*1)/1.5=1/3. Their mean is2/3.
        torch.testing.assert_close(result['patch_cosine'], torch.tensor(2/3))
        result['patch_cosine'].backward()
        self.assertIsNone(clean.grad)
        self.assertEqual(dirty.grad[0, 1].abs().sum().item(), 0)
        self.assertGreater(dirty.grad[0, 0].abs().sum().item(), 0)

    def test_all_occluded_is_differentiable_zero(self):
        tokens = torch.randn(2, 4, 3, requires_grad=True)
        result = compute_consistency(torch.zeros(2, 2), torch.zeros(2, 2), torch.tensor([0, 1]),
                                     clean_tokens=torch.randn(2, 4, 3), dirty_tokens=tokens,
                                     influence=torch.ones(2, 4, 4), patch_size=2)
        self.assertEqual(result['patch_cosine'].item(), 0)
        result['patch_cosine'].backward()
        self.assertEqual(tokens.grad.abs().sum().item(), 0)

    def test_low_precision_finite_and_identical_tokens(self):
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.tensor([[1000., -1000.]], dtype=dtype, requires_grad=True)
            tokens = torch.tensor([[[1., 2.]]], dtype=dtype, requires_grad=True)
            result = compute_consistency(logits, -logits, torch.tensor([0]), reliable=True,
                                         clean_tokens=tokens, dirty_tokens=tokens,
                                         influence=torch.zeros(1, 14, 14))
            self.assertTrue(torch.isfinite(result['global_kl']))
            self.assertLess(abs(result['patch_cosine'].item()), 1e-6)
            self.assertEqual(result['global_kl'].dtype, torch.float32)

    def test_reject_partial_or_mismatched_patch_geometry(self):
        args = (torch.zeros(1, 2), torch.zeros(1, 2), torch.tensor([0]))
        with self.assertRaises(ValueError):
            compute_consistency(*args, clean_tokens=torch.zeros(1, 1, 3))
        with self.assertRaises(ValueError):
            compute_consistency(*args, clean_tokens=torch.zeros(1, 1, 3), dirty_tokens=torch.zeros(1, 1, 3),
                                influence=torch.zeros(1, 15, 14))


if __name__ == '__main__':
    unittest.main()
