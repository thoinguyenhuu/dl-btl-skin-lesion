import random
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from artifacts import ARTIFACT_FNS, add_artifacts


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.full((224, 224, 3), 200, dtype=np.uint8))

    def test_seeded_worker_stream_replays_images(self):
        random.seed(17)
        first = [np.asarray(add_artifacts(self.image)) for _ in range(3)]
        random.seed(17)
        replay = [np.asarray(add_artifacts(self.image)) for _ in range(3)]
        for a, b in zip(first, replay):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(first[0], first[1]))

    def test_optional_mask_preserves_pixels_and_rng_state(self):
        for severity in ('light', 'heavy'):
            for kind in ARTIFACT_FNS:
                a, b = random.Random(37), random.Random(37)
                plain = add_artifacts(self.image, severity, a, [kind])
                masked, influence = add_artifacts(self.image, severity, b, [kind], return_mask=True)
                np.testing.assert_array_equal(plain, masked)
                self.assertEqual(a.getstate(), b.getstate())
                self.assertEqual(influence.dtype, np.float32)
                self.assertEqual(influence.shape, (224, 224))
                self.assertGreater(float(influence.max()), 0)
                self.assertGreaterEqual(float(influence.min()), 0)
                self.assertLessEqual(float(influence.max()), 1)
                changed = np.any(np.asarray(masked) != np.asarray(self.image), axis=2)
                self.assertTrue(np.all(influence[changed] > 0))

    def test_composition_matches_sequential_influences(self):
        rng = random.Random(73)
        first, a = add_artifacts(self.image, 'heavy', rng, ['hair'], return_mask=True)
        expected, b = add_artifacts(first, 'heavy', rng, ['vignette'], return_mask=True)
        actual, combined = add_artifacts(self.image, 'heavy', random.Random(73),
                                         ['hair', 'vignette'], return_mask=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(combined, 1 - (1-a)*(1-b), atol=1e-7)

    def test_vignette_influence_is_attenuation(self):
        dirty, influence = add_artifacts(self.image, 'heavy', random.Random(1),
                                         ['vignette'], return_mask=True)
        np.testing.assert_allclose(np.asarray(dirty)[..., 0], 200*(1-influence), atol=1.01)
        self.assertEqual(influence[112, 112], 0)

    def test_empty_types_is_identity(self):
        out, influence = add_artifacts(self.image, types=[], return_mask=True)
        np.testing.assert_array_equal(out, self.image)
        np.testing.assert_array_equal(influence, np.zeros((224, 224), np.float32))


if __name__ == '__main__':
    unittest.main()
