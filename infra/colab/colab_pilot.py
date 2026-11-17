"""RASC v2 pilot on a Colab T4 session: same frozen protocol as the Kaggle runner.

Runs inside /content. Expects rasc_v2_code.zip and kaggle.json already uploaded.
Downloads the public resized ISIC dataset with the user's Kaggle credentials,
then removes the credential file. Validation-only; no test/PAD access.
"""
import csv
import hashlib
import shutil
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

START = time.monotonic()
WORK = Path('/content')
CODE = WORK/'rasc_v2_code'
OUT = WORK/'rasc_v2'
BUDGET_GPU_HOURS = 8.0
EXPECTED_DATASET = 'nguyenhuuthoi/dl-btl-rasc-v2-code'
IMAGE_DATASET = 'nischaydnk/isic-2019-jpg-256x256-resized'


def run(command, deadline):
    print('RUN', json.dumps(command), flush=True)
    subprocess.run(command, check=True, timeout=max(1, deadline-time.monotonic()),
                   env={**os.environ, 'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})


def main():
    import torch
    assert torch.cuda.is_available(), 'Colab session has no CUDA GPU'
    devices = torch.cuda.device_count()
    print('GPU:', torch.cuda.get_device_name(0), 'x', devices, flush=True)
    deadline = START + BUDGET_GPU_HOURS*3600/devices - 120

    with zipfile.ZipFile(WORK/'rasc_v2_code.zip') as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.parts[0] != 'rasc_v2_code':
                raise ValueError('Unsafe archive member: '+name)
        archive.extractall(WORK)
    bundle = json.loads((CODE/'rasc_bundle.json').read_text())
    assert bundle['schema'] == 'rasc-v2' and bundle['dataset_id'] == EXPECTED_DATASET
    for name, expected in bundle['files'].items():
        assert hashlib.sha256((CODE/name).read_bytes()).hexdigest() == expected, 'hash mismatch '+name

    # Credentials: move uploaded kaggle.json into place, delete after download.
    cred = Path.home()/'.kaggle'/'kaggle.json'
    cred.parent.mkdir(exist_ok=True)
    run([sys.executable, '-m', 'pip', 'install', '--quiet', 'kaggle'], deadline)
    data_root = WORK/'data'
    hits = list(data_root.rglob('ISIC_0000000.jpg'))
    if not hits:
        (WORK/'kaggle.json').replace(cred)
        cred.chmod(0o600)
        try:
            run(['kaggle', 'datasets', 'download', '-d', IMAGE_DATASET,
                 '-p', str(data_root), '--unzip'], deadline)
        finally:
            cred.unlink(missing_ok=True)
        hits = list(data_root.rglob('ISIC_0000000.jpg'))
    assert len(hits) == 1, f'ambiguous image root: {hits}'
    data = hits[0].parent

    split = CODE/'data/split.csv'
    with split.open(newline='') as f:
        rows = list(csv.DictReader(f))
    missing = [r['image'] for r in rows if r['fold'] in ('train', 'val') and not (data/(r['image']+'.jpg')).is_file()]
    assert not missing, f'{len(missing)} train/val images missing; first {missing[:3]}'

    import importlib.metadata
    import importlib.util
    if importlib.util.find_spec('torchao'):
        ver = tuple(map(int, importlib.metadata.version('torchao').split('+')[0].split('.')[:2]))
        if ver < (0, 16):
            run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'], deadline)

    OUT.mkdir(exist_ok=True)
    (OUT/'allocation.json').write_text(json.dumps({
        'platform': 'colab-cli', 'assigned_gpus': devices,
        'gpu_names': [torch.cuda.get_device_name(i) for i in range(devices)],
        'budget_gpu_hours': BUDGET_GPU_HOURS,
        'archive_sha256': hashlib.sha256((WORK/'rasc_v2_code.zip').read_bytes()).hexdigest()}, indent=2))

    if not (OUT/'smoke_cuda/smoke.json').exists():
        shutil.rmtree(OUT/'smoke_cuda', ignore_errors=True)
        run([sys.executable, str(CODE/'scripts/smoke_rasc.py'), '--data', str(data), '--split', str(split),
             '--out', str(OUT/'smoke_cuda'), '--fp16'], deadline)

    classes = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
    benchmark_rows = []
    for fold, count in (('train', 16), ('val', 2)):
        for label in classes:
            benchmark_rows.extend([r for r in rows if r['fold'] == fold and r['label'] == label][:count])
    bench_split = OUT/'benchmark_split.csv'
    with bench_split.open('w', newline='') as f:
        w = csv.DictWriter(f, ['image', 'label', 'fold'])
        w.writeheader()
        w.writerows({k: r[k] for k in ('image', 'label', 'fold')} for r in benchmark_rows)
    if not (OUT/'throughput_only/summary.json').exists():
        shutil.rmtree(OUT/'throughput_only', ignore_errors=True)
        benchmark_start = time.monotonic()
        run([sys.executable, str(CODE/'src/train.py'), '--data', str(data), '--split', str(bench_split),
             '--out', str(OUT), '--run_name', 'throughput_only', '--epochs', '1', '--batch', '16',
             '--accumulate', '4', '--val_batch', '16', '--workers', '2', '--tau', '.5', '--lam', '1',
             '--patch_weight', '.5', '--reliable', '--art_prob', '1', '--fp16'], deadline)
    else:
        benchmark_start = time.monotonic()
    benchmark = json.loads((OUT/'throughput_only/summary.json').read_text())
    train_samples = sum(r['fold'] == 'train' for r in rows)
    forecast = 6*(benchmark['elapsed_seconds']*train_samples/128*15*1.5+60)
    (OUT/'throughput_forecast.json').write_text(json.dumps({
        'benchmark_seconds': benchmark['elapsed_seconds'], 'benchmark_total_wall': time.monotonic()-benchmark_start,
        'six_run_forecast_seconds': forecast, 'remaining_wall_seconds': deadline-time.monotonic(),
        'forecast_gpu_hours': forecast*devices/3600}, indent=2))
    print('FORECAST hours:', forecast*devices/3600, flush=True)
    if forecast > deadline-time.monotonic():
        raise RuntimeError('Forecast exceeds approved pilot cap; no 15epoch pilot started')

    run([sys.executable, str(CODE/'scripts/run_rasc_protocol.py'), '--stage', 'pilot', '--data', str(data),
         '--split', str(split), '--out', str(OUT/'runs'), '--manifest', str(OUT/'pilot_manifest.json'),
         '--execute', '--wall_budget_seconds', str(deadline-time.monotonic()-90)], deadline)
    if not (OUT/'selection.json').exists():
        run([sys.executable, str(CODE/'scripts/select_rasc.py'), '--manifest', str(OUT/'pilot_manifest.json'),
             '--split', str(split), '--out', str(OUT/'selection.json')], deadline)
    manifest = json.loads((OUT/'pilot_manifest.json').read_text())
    selection = json.loads((OUT/'selection.json').read_text())
    if selection['selected'] and not (OUT/'paired_validation.json').exists():
        reference = next(r for r in manifest['runs'] if r['method'] == 'uniform')
        candidate = next(r for r in manifest['runs'] if r['name'] == selection['selected']['name'])
        run([sys.executable, str(CODE/'scripts/analyze_robustness.py'), '--reference', reference['run_dir'],
             '--candidate', candidate['run_dir'], '--split', str(split),
             '--metadata', str(CODE/'data/isic2019_256/ISIC_2019_Training_Metadata.csv'),
             '--out', str(OUT/'paired_validation.json')], deadline)
    (OUT/'completion.json').write_text(json.dumps({'completed': True, 'wall_seconds': time.monotonic()-START,
                'conservative_gpu_hours': (time.monotonic()-START)*devices/3600}, indent=2))
    print('PILOT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
