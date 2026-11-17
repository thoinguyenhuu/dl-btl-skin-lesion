import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_robustness import CLASSES, paired_bootstrap, prediction_changes, read_predictions, sample_group_indices


class RobustnessTests(unittest.TestCase):
    def write_csv(self, root, rows):
        path = Path(root)/'pred.csv'
        with path.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image']+CLASSES)
            w.writerows(rows)
        return path

    def test_row_order_does_not_change_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.write_csv(root, [['b',0,2,0,0,0,0,0,0], ['a',3,0,0,0,0,0,0,0]])
            p = read_predictions(path, ['a','b'])
            np.testing.assert_array_equal(p.argmax(1), [0,1])
            np.testing.assert_allclose(p.sum(1), 1)

    def test_missing_duplicate_extra_and_invalid_probabilities_rejected(self):
        base = ['a',1,0,0,0,0,0,0,0]
        cases = ([base], [base,base], [base,['c',1,0,0,0,0,0,0,0]],
                 [base,['b',-1,2,0,0,0,0,0,0]], [base,['b',float('nan'),1,0,0,0,0,0,0]])
        with tempfile.TemporaryDirectory() as root:
            for rows in cases:
                with self.assertRaises(ValueError):
                    read_predictions(self.write_csv(root, rows), ['a','b'])

    def test_harm_rate_conditions_on_clean_correct(self):
        stats = prediction_changes(np.array([0,1,2,3]), np.array([0,0,2,0]), np.array([1,1,2,3]))
        self.assertEqual(stats['clean_correct_count'], 2)
        self.assertEqual(stats['clean_correct_to_dirty_wrong_count'], 1)
        self.assertEqual(stats['clean_correct_to_dirty_wrong_rate'], .5)
        self.assertEqual(stats['flip_rate'], .75)

    def test_group_sampling_keeps_all_lesion_members(self):
        groups = [np.array([0,2]), np.array([1]), np.array([3,4,5])]
        for seed in range(10):
            indices = sample_group_indices(groups, np.random.default_rng(seed))
            counts = np.bincount(indices, minlength=6)
            self.assertEqual(counts[0], counts[2])
            self.assertEqual(counts[3], counts[4])
            self.assertEqual(counts[4], counts[5])

    def test_bootstrap_is_paired_and_deterministic(self):
        y = np.array([0,0,1,1])
        same = {'clean':np.array([0,1,1,1]), 'heavy':np.array([1,0,1,0])}
        groups = [np.array([0,1]), np.array([2,3])]
        first = paired_bootstrap(y, same, same, groups, 20, 7)
        self.assertEqual(first, paired_bootstrap(y, same, same, groups, 20, 7))
        for condition in first.values():
            self.assertEqual(condition['macro_f1'], [0.,0.])


if __name__ == '__main__':
    unittest.main()
