"""Frozen jobs must carry the exact approved selection, never an unsupported pilot."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def selection(self):
        return {'supported': True, 'held_out': None,
                'reference': {'clean': .60, 'heavy': .55},
                'selected': {'name': 'pilot_full_g1_p0.5_s0', 'clean': .61,
                             'heavy': .56, 'global_weight': 1., 'patch_weight': .5}}

    def package(self, directory, selection):
        source = directory / 'approved.json'
        source.write_text(json.dumps(selection), encoding='utf-8')
        destination = directory / 'bundle'
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/package_rasc.py'),
             '--out', str(destination), '--selection', str(source),
             '--dataset_id', 'nguyenhuuthoi/dl-btl-rasc-v2-frozen-code'],
            capture_output=True, text=True, timeout=30)
        return result, source, destination

    def test_frozen_archive_retains_exact_selection_and_integrity_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, source, destination = self.package(Path(tmp), self.selection())
            self.assertEqual(result.returncode, 0, result.stderr)
            with zipfile.ZipFile(destination / 'rasc_v2_code.zip') as archive:
                manifest = json.loads(archive.read('rasc_v2_code/rasc_bundle.json'))
                self.assertEqual(manifest['stage'], 'frozen')
                selected_bytes = archive.read('rasc_v2_code/' + manifest['selection_file'])
                self.assertEqual(selected_bytes, source.read_bytes())
                self.assertEqual(manifest['files'][manifest['selection_file']],
                                 hashlib.sha256(source.read_bytes()).hexdigest())
                for name, expected in manifest['files'].items():
                    self.assertEqual(hashlib.sha256(archive.read('rasc_v2_code/' + name)).hexdigest(), expected)
                self.assertFalse(any(name.endswith(('.jpg', '.png')) or 'kaggle.json' in name
                                     for name in archive.namelist()))

    def test_unsupported_or_heldout_selection_creates_no_frozen_archive(self):
        for change in ({'supported': False}, {'held_out': 'hair'}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                selection = {**self.selection(), **change}
                result, _, destination = self.package(Path(tmp), selection)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
