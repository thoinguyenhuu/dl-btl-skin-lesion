import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_rasc_protocol import experiment_configs
from select_rasc import choose_candidate


class ProtocolTests(unittest.TestCase):
    def test_preregistered_ties_and_clean_constraint(self):
        reference = {'clean':.6, 'heavy':.5}
        candidates = [dict(name='bad',clean=.58,heavy=.9,global_weight=.5,patch_weight=.1),
                      dict(name='large',clean=.6,heavy=.55,global_weight=1.,patch_weight=.5),
                      dict(name='small',clean=.6,heavy=.55,global_weight=.5,patch_weight=.1)]
        result = choose_candidate(reference,candidates)
        self.assertEqual(result['selected']['name'],'small')
        self.assertTrue(result['supported'])
        self.assertFalse(choose_candidate(reference,candidates[:1])['supported'])
        self.assertFalse(choose_candidate(reference,[dict(name='negative',clean=.6,heavy=.49,
                                                         global_weight=.5,patch_weight=.1)])['supported'])

    def test_leaveout_is_excluded_from_training_and_selection(self):
        configs = experiment_configs('leaveout_pilot',held_out='hair')
        self.assertEqual(len(configs),6)
        for config in configs:
            self.assertNotIn('hair',config['train_artifacts'])
            self.assertEqual(config['selection_artifacts'],config['train_artifacts'])
        with self.assertRaises(ValueError):
            experiment_configs('leaveout',held_out='hair', selection={'supported':True,'held_out':None})

    def test_seed_and_method_factors_are_not_confounded(self):
        selected = {'supported':True,'held_out':None,'selected':{'global_weight':.5,'patch_weight':.1}}
        configs = experiment_configs('frozen',selection=selected)
        self.assertEqual(len(configs),12)
        for seed in range(3):
            rows = [r for r in configs if r['seed']==seed]
            self.assertEqual({r['method'] for r in rows}, {'aug_la','uniform','reliable','full'})
            self.assertTrue(all(r['tau']==.5 and r['epochs']==15 for r in rows))

    def test_lane_partitioning_only_touches_own_runs(self):
        import json, tempfile
        from run_rasc_protocol import execute_manifest
        with tempfile.TemporaryDirectory() as tmp:
            records = []
            for i in range(6):
                run_dir = Path(tmp)/f'run{i}'
                run_dir.mkdir()
                completed = (i % 2 == 0)  # lane0 owns even, lane1 owns odd
                (run_dir/'summary.json').write_text(json.dumps(
                    {'completed':completed,'epochs_completed':15 if completed else 3}))
                records.append({'name':f'run{i}','epochs':15,'run_dir':str(run_dir),
                                'train_command':[],'eval_commands':[]})
            manifest = {'runs':records}
            self.assertEqual(execute_manifest(manifest,60,lane=0,lanes=2),[])
            with self.assertRaises(FileExistsError):
                execute_manifest(manifest,60,lane=1,lanes=2)
            with self.assertRaises(ValueError):
                execute_manifest(manifest,60,lane=2,lanes=2)

    def test_concurrent_manifest_creation_never_reads_partial_json(self):
        import json, tempfile, threading
        from run_rasc_protocol import create_manifest_atomically
        manifest = {'stage':'pilot','held_out':None,'split_sha256':'a'*64,
                    'source_sha256':'b'*64,'runs':[{'name':f'r{i}'} for i in range(6)]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'manifest.json'
            results, errors = [], []
            def worker():
                try:
                    results.append(create_manifest_atomically(path, json.loads(json.dumps(manifest))))
                except Exception as exc:  # noqa: BLE001 - surface any race failure
                    errors.append(exc)
            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads: t.start()
            for t in threads: t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 8)
            self.assertEqual(json.loads(path.read_text()), manifest)
            other = dict(manifest, runs=[{'name':'different'}])
            with self.assertRaises(ValueError):
                create_manifest_atomically(path, other)


if __name__ == '__main__':
    unittest.main()
