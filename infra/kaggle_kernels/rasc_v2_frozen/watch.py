"""Watch one submitted version; download/verify on success, never submit or retry training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kaggle_pool_mcp import operations
from kaggle_pool_mcp.vault import find_account, load_vault

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / 'results/rasc_v2/frozen_submission_20261118.json'
OUT = ROOT / 'results/rasc_v2/kaggle_frozen_v1'
CLI = str(Path(sys.executable).with_name('kaggle'))


def main():
    record = json.loads(RECORD.read_text())
    ref = record['kernel_ref'] + '/' + str(record['version'])
    account = find_account(load_vault(), record['account'])
    env = {**os.environ, 'KAGGLE_USERNAME': account['username'], 'KAGGLE_KEY': account['key']}
    os.environ['PATH'] = str(Path(CLI).parent) + os.pathsep + os.environ['PATH']
    deadline = time.monotonic() + 16 * 3600
    previous = None
    print('FROZEN_WATCH_STARTED ' + ref, flush=True)
    while time.monotonic() < deadline:
        response = json.loads(operations.call('kernels_status', record['account'], ref=ref))
        status = response['status']
        if status != previous:
            print('STATUS ' + status, flush=True)
            record['status'] = status
            RECORD.write_text(json.dumps(record, indent=2) + '\n')
            previous = status
        if status.lower() in ('complete', 'completed'):
            subprocess.run([CLI, 'kernels', 'output', ref, '--page-size', '200',
                            '--file-pattern', '^rasc_v2_frozen/', '--path', str(OUT)],
                           env=env, check=True, timeout=900)
            base = OUT / 'rasc_v2_frozen'
            completion = json.loads((base / 'completion.json').read_text())
            assert completion['completed'] and completion['runs_completed'] == 12
            manifest = json.loads((base / 'frozen_manifest.json').read_text())
            assert manifest['stage'] == 'frozen' and manifest['fold'] == 'val'
            assert len(manifest['runs']) == 12 and manifest['artifact_seeds'] == [42, 43, 44]
            for run in manifest['runs']:
                directory = base / 'runs' / run['name']
                summary = json.loads((directory / 'summary.json').read_text())
                assert summary['completed'] and summary['epochs_completed'] == 15
                assert (directory / 'best.pt').stat().st_size > 0
                for seed in (42, 43, 44):
                    predictions = directory if seed == 42 else directory / f'artifact_seed{seed}'
                    for condition in ('clean', 'light', 'heavy'):
                        assert (predictions / f'pred_val_{condition}.csv').is_file()
            aggregate = json.loads((base / 'seed_summary.json').read_text())
            assert len(aggregate['methods']) == 4
            for method in aggregate['methods'].values():
                assert sorted(run['training_seed'] for run in method['runs']) == [0, 1, 2]
            record['status'] = 'COMPLETE_OUTPUTS_VERIFIED'
            record['download_directory'] = str(base.relative_to(ROOT))
            record['completion'] = completion
            RECORD.write_text(json.dumps(record, indent=2) + '\n')
            print('FROZEN_OUTPUTS_VERIFIED 12 runs x 15 epochs; checkpoints and 3 renderer seeds present.', flush=True)
            return
        if status.lower() in ('error', 'failed', 'cancelled', 'canceled'):
            print('TERMINAL ' + json.dumps(response), flush=True)
            print(operations.call('kernels_logs', record['account'], ref=ref, tail_lines=60), flush=True)
            raise RuntimeError('Submitted version failed; no automatic training resubmission')
        time.sleep(120)
    raise TimeoutError('16-hour watcher deadline; inspect the recorded version, do not resubmit blindly')


if __name__ == '__main__':
    main()
