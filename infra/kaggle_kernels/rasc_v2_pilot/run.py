"""Private validation-only pilot/frozen runner, with two independent GPU lanes.

The bundle selects the stage. Frozen runs retain the approved loss configuration,
use fixed fp16 execution and a 20 assigned-GPU-hour cap.
"""
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

START = time.monotonic()
WORK = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
DATASET_IDS = {'pilot':'nguyenhuuthoi/dl-btl-rasc-v2-code',
               'frozen':'nguyenhuuthoi/dl-btl-rasc-v2-frozen-code'}
IMAGE_DATASET = 'isic-2019-jpg-256x256-resized'
WALL_CAP_SECONDS = 12*3600
GPU_HOUR_CAPS = {'pilot':24, 'frozen':20}
CONTENTION = 1.6  # two training lanes sharing4 vCPUs; forecast margin, verified live


def run(command, deadline, env=None):
    print('RUN',json.dumps(command),flush=True)
    subprocess.run(command,check=True,timeout=max(1,deadline-time.monotonic()),
                   env={**os.environ,'PYTHONUTF8':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
                        **(env or {})})


def main():
    import torch
    devices = torch.cuda.device_count()
    if not 1 <= devices <= 2:
        raise RuntimeError(f'Expected1-2CUDA GPUs, got{devices}')
    lanes = devices
    archives = list(INPUT.rglob('rasc_v2_code.zip'))
    extracted = list(INPUT.rglob('rasc_bundle.json'))
    if len(archives) == 1:
        archive_path = archives[0]
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                path = Path(name)
                if path.is_absolute() or '..' in path.parts or path.parts[0] != 'rasc_v2_code':
                    raise ValueError('Unsafe or unexpected archive member')
            archive.extractall(WORK)
        code = WORK/'rasc_v2_code'
        archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    elif len(extracted) == 1:
        # Kaggle auto-extracts dataset zips on mount; use the mounted tree directly.
        code = extracted[0].parent
        archive_sha = None
    else:
        raise RuntimeError(f'Expected one RASC archive or extracted bundle, found {len(archives)}/{len(extracted)}')
    bundle = json.loads((code/'rasc_bundle.json').read_text())
    stage = bundle.get('stage', 'pilot')
    if bundle['schema'] != 'rasc-v2' or bundle['dataset_id'] != DATASET_IDS.get(stage):
        raise ValueError('Wrong code dataset or experiment stage')
    budget_gpu_hours = GPU_HOUR_CAPS[stage]
    deadline = START + min(WALL_CAP_SECONDS,budget_gpu_hours*3600/devices) - 120
    for name,expected in bundle['files'].items():
        if hashlib.sha256((code/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Bundle hash mismatch: '+name)
    mounts = [p for p in INPUT.rglob(IMAGE_DATASET) if p.is_dir()]
    if len(mounts) != 1:
        raise RuntimeError('Expected explicit ISIC image dataset mount, got '+str(mounts))
    images = list(mounts[0].rglob('ISIC_0000000.jpg'))
    if len(images) != 1:
        raise RuntimeError('Ambiguous ISIC training image root')
    data = images[0].parent
    # v4 trained straight off the read-only /kaggle/input mount at 21.2s/512 vs 7.9s
    # on Colab local disk: copy train+val images to working disk before benchmarking.
    local_data = WORK/'isic256_local'
    if not local_data.is_dir():
        shutil.copytree(data, local_data)
    data = local_data
    split = code/'data/split.csv'
    with split.open(newline='') as f:
        rows = list(csv.DictReader(f))
    missing = [r['image'] for r in rows if r['fold'] in ('train','val') and not (data/(r['image']+'.jpg')).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} train/val images missing; first{missing[:3]}')
    if importlib.util.find_spec('torchao') and tuple(map(int,importlib.metadata.version('torchao').split('+')[0].split('.')[:2])) < (0,16):
        run([sys.executable,'-m','pip','uninstall','-y','torchao'],deadline)
    run([sys.executable,'-m','pip','install','--quiet','timm==1.0.31','peft==0.21.2'],deadline)
    output = WORK/('rasc_v2_frozen' if stage == 'frozen' else 'rasc_v2')
    output.mkdir(exist_ok=False)
    (output/'allocation.json').write_text(json.dumps({
        'assigned_gpus':devices,'gpu_names':[torch.cuda.get_device_name(i) for i in range(devices)],
        'lanes':lanes,'contention_factor':CONTENTION,'stage':stage,
        'dataset_id':bundle['dataset_id'],'bundle_files':bundle['files'],
        'budget_gpu_hours':budget_gpu_hours,'hard_wall_cap_seconds':WALL_CAP_SECONDS,
        'archive_sha256':archive_sha},indent=2))
    if not (output/'smoke_cuda/smoke.json').exists():
        run([sys.executable,str(code/'scripts/smoke_rasc.py'),'--data',str(data),'--split',str(split),
             '--out',str(output/'smoke_cuda'),'--fp16'],deadline)
    # Benchmark 512train+16val (64/class) per variant; v4 showed Kaggle-vs-Colab2.7x gap,
    # so choose the fastest of fp16w2 / fp16w0 / bf16w2 before committing the pilot.
    benchmark_rows = []
    classes = ['MEL','NV','BCC','AK','BKL','DF','VASC','SCC']
    for fold,count in (('train',64),('val',2)):
        for label in classes:
            benchmark_rows.extend([r for r in rows if r['fold']==fold and r['label']==label][:count])
    bench_split = output/'benchmark_split.csv'
    with bench_split.open('w',newline='') as f:
        w = csv.DictWriter(f,['image','label','fold'])
        w.writeheader()
        w.writerows({k:r[k] for k in ('image','label','fold')} for r in benchmark_rows)
    variants = [('bench_fp16_w2',['--fp16'],'2'),('bench_fp16_w0',['--fp16'],'0')]
    if torch.cuda.is_bf16_supported():
        variants.append(('bench_bf16_w2',['--bf16'],'2'))
    bench_results = {}
    train_samples = sum(r['fold']=='train' for r in rows)
    for name,precision,workers in variants:
        if (output/name/'summary.json').exists():
            summary = json.loads((output/name/'summary.json').read_text())
            if summary.get('completed'):
                bench_results[name] = summary['elapsed_seconds']
                continue
        (output/name).rmdir() if (output/name).exists() and not any((output/name).iterdir()) else None
        run([sys.executable,str(code/'src/train.py'),'--data',str(data),'--split',str(bench_split),
             '--out',str(output),'--run_name',name,'--epochs','1','--batch','32',
             '--accumulate','2','--val_batch','32','--workers',workers,'--tau','.5','--lam','1',
             '--patch_weight','.5','--reliable','--art_prob','1']+precision,deadline)
        summary = json.loads((output/name/'summary.json').read_text())
        bench_results[name] = summary['elapsed_seconds']
    best_name = 'bench_fp16_w2' if stage == 'frozen' else min(bench_results,key=bench_results.get)
    best_seconds = bench_results[best_name]
    run_count = 12 if stage == 'frozen' else 6
    runs_per_lane = -(-run_count//lanes)
    evaluation_allowance = 300 if stage == 'frozen' else 60
    forecast_wall = runs_per_lane*(best_seconds*train_samples/512*15*1.25+evaluation_allowance)
    forecast_gpu_hours = forecast_wall*devices/3600
    (output/'throughput_forecast.json').write_text(json.dumps({
        'benchmarks':bench_results,'chosen':best_name,'benchmark_seconds':best_seconds,
        'lanes':lanes,'runs_per_lane':runs_per_lane,
        'run_count':run_count,'forecast_wall_seconds':forecast_wall,
        'remaining_wall_seconds':deadline-time.monotonic(),
        'forecast_gpu_hours':forecast_gpu_hours},indent=2))
    if forecast_wall > deadline-time.monotonic() or forecast_gpu_hours > budget_gpu_hours:
        raise RuntimeError('Forecast exceeds approved stage cap; no15epoch run was started')
    manifest_path = output/f'{stage}_manifest.json'
    protocol = [sys.executable,str(code/'scripts/run_rasc_protocol.py'),'--stage',stage,
                '--data',str(data),'--split',str(split),'--out',str(output/'runs'),
                '--manifest',str(manifest_path),'--batch','32','--accumulate','2',
                '--precision','fp16','--workers','2']
    if stage == 'frozen':
        protocol += ['--selection',str(code/bundle['selection_file'])]
    # Create the complete shared manifest before either GPU lane can read it.
    run(protocol,deadline)
    # Launch all lanes in parallel; each lane trains its own subset on its own GPU.
    processes = []
    for lane in range(lanes):
        env = {**os.environ,'PYTHONUTF8':'1','CUDA_VISIBLE_DEVICES':str(lane)}
        log_path = output/f'protocol_lane{lane}.log'
        handle = open(log_path,'w')
        processes.append((subprocess.Popen(
            protocol+['--lane',str(lane),'--lanes',str(lanes),
                      '--execute','--wall_budget_seconds',str(deadline-time.monotonic()-90)],
            stdout=handle,stderr=subprocess.STDOUT,env=env),handle,log_path))
    failures = []
    for index,(process,handle,log_path) in enumerate(processes):
        code_returned = None
        while code_returned is None:
            try:
                code_returned = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                if time.monotonic() > deadline:
                    process.kill()
                    raise RuntimeError(f'LANE{index} exceeded hard deadline; killing')
        handle.close()
        print(f'LANE{index} exit {code_returned}; tail:',flush=True)
        tail = log_path.read_text().splitlines()[-15:]
        print('\n'.join(tail),flush=True)
        if code_returned:
            failures.append(index)
    if failures:
        raise RuntimeError(f'Protocol lanes failed: {failures}')
    if stage == 'pilot':
        run([sys.executable,str(code/'scripts/select_rasc.py'),'--manifest',str(manifest_path),
             '--split',str(split),'--out',str(output/'selection.json')],deadline)
        manifest = json.loads(manifest_path.read_text())
        selection = json.loads((output/'selection.json').read_text())
        if selection['selected']:
            reference = next(r for r in manifest['runs'] if r['method']=='uniform')
            candidate = next(r for r in manifest['runs'] if r['name']==selection['selected']['name'])
            run([sys.executable,str(code/'scripts/analyze_robustness.py'),'--reference',reference['run_dir'],
                 '--candidate',candidate['run_dir'],'--split',str(split),
                 '--metadata',str(code/'data/isic2019_256/ISIC_2019_Training_Metadata.csv'),
                 '--out',str(output/'paired_validation.json')],deadline)
    else:
        run([sys.executable,str(code/'scripts/summarize_rasc.py'),'--manifest',str(manifest_path),
             '--split',str(split),'--out',str(output/'seed_summary.json')],deadline)
        shutil.copyfile(code/bundle['selection_file'],output/'selection.json')
    # This cache was created by this runner, and must not become 25k output files.
    shutil.rmtree(local_data)
    (output/'completion.json').write_text(json.dumps({'completed':True,'stage':stage,
                'runs_completed':run_count,'wall_seconds':time.monotonic()-START,
                'conservative_gpu_hours':(time.monotonic()-START)*devices/3600},indent=2))
    print(stage.upper()+'_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
