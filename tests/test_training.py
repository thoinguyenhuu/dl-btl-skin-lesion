import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train import TrainISIC, accumulation_window_samples, parse_args


class TrainingTests(unittest.TestCase):
    def test_partial_accumulation_matches_full_batch_gradients(self):
        x = torch.arange(10, dtype=torch.float32).reshape(5, 2)/10
        y = torch.tensor([0, 1, 0, 1, 1])
        full = torch.nn.Linear(2, 2)
        micro = torch.nn.Linear(2, 2)
        micro.load_state_dict(full.state_dict())
        torch.nn.functional.cross_entropy(full(x), y).backward()
        for step, start in enumerate(range(0, 5, 2)):
            xb, yb = x[start:start+2], y[start:start+2]
            n = accumulation_window_samples(step, 3, 2, 5, 4)
            (torch.nn.functional.cross_entropy(micro(xb), yb)*len(xb)/n).backward()
        for a, b in zip(full.parameters(), micro.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_mask_batch_without_artifact_is_zero(self):
        with tempfile.TemporaryDirectory() as root:
            Image.new('RGB', (256, 256), (100, 120, 140)).save(Path(root)/'a.jpg')
            ds = TrainISIC([{'image': 'a', 'label': 'MEL'}], root,
                           art_prob=0, two_view=True, return_mask=True)
            clean, dirty, applied, label, influence = ds[0]
            torch.testing.assert_close(clean, dirty)
            self.assertFalse(applied)
            self.assertEqual(label, 0)
            self.assertEqual(influence.sum().item(), 0)

    def test_invalid_consistency_settings_rejected(self):
        for flags in (['--patch_weight', '-1'], ['--reliable', '--art_prob', '0'],
                      ['--accumulate', '0'], ['--art_types']):
            with self.assertRaises(SystemExit):
                parse_args(['--run_name', 'test']+flags)


if __name__ == '__main__':
    unittest.main()
