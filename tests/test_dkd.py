"""DKD invariants: decomposition, teacher detach, extreme logits and CLI contract."""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from consistency import compute_decoupled_consistency
from train import parse_args


class DecoupledTests(unittest.TestCase):
    def test_recovers_ordinary_kl_with_coupled_non_target_weight(self):
        teacher = torch.tensor([[2., -1., .5], [-2., 1., 3.]])
        student = torch.tensor([[-1., 2., .2], [1., -2., .4]])
        labels = torch.tensor([0, 1])
        for temperature in (1., 4.):
            for t, s, y in zip(teacher, student, labels):
                p = (t / temperature).softmax(0)
                result = compute_decoupled_consistency(t[None], s[None], y[None], temperature=temperature)
                expected = F.kl_div((s / temperature).log_softmax(0), p, reduction='sum') * temperature**2
                actual = result['target_kl'] + (1-p[y]) * result['non_target_kl']
                torch.testing.assert_close(actual, expected)

    def test_only_student_receives_gradients(self):
        teacher = torch.tensor([[2., 1., -1.]], requires_grad=True)
        student = torch.tensor([[-1., 1., 2.]], requires_grad=True)
        result = compute_decoupled_consistency(teacher, student, torch.tensor([0]), alpha=.5, beta=2.)
        torch.testing.assert_close(result['loss'], .5*result['target_kl'] + 2*result['non_target_kl'])
        result['loss'].backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.norm().item(), 0.)

    def test_non_target_term_does_not_move_target_logit(self):
        teacher = torch.tensor([[4., 2., -1.]])
        student = torch.tensor([[1., -1., 2.]], requires_grad=True)
        result = compute_decoupled_consistency(teacher, student, torch.tensor([0]), alpha=0.)
        result['loss'].backward()
        self.assertEqual(student.grad[0, 0].item(), 0.)
        self.assertGreater(student.grad[0, 1:].norm().item(), 0.)

    def test_identical_and_saturated_predictions(self):
        for dtype in (torch.float16, torch.bfloat16):
            teacher = torch.tensor([[1000., -1000., 0.]], dtype=dtype)
            same = compute_decoupled_consistency(teacher, teacher, torch.tensor([0]))
            self.assertLess(abs(same['loss'].item()), 1e-6)
            student = (-teacher).requires_grad_()
            result = compute_decoupled_consistency(teacher, student, torch.tensor([0]))
            result['loss'].backward()
            self.assertTrue(torch.isfinite(result['loss']))
            self.assertTrue(torch.isfinite(student.grad).all())

    def test_dkd_rejects_incompatible_training_flags(self):
        base = ['--run_name', 'test', '--consistency', 'dkd', '--lam', '1', '--art_prob', '1']
        for extra in (['--dkd_beta', '-1'], ['--dkd_temperature', '0'],
                      ['--dkd_alpha', 'nan'], ['--reliable'], ['--patch_weight', '.5']):
            with self.assertRaises(SystemExit):
                parse_args(base + extra)


if __name__ == '__main__':
    unittest.main()
