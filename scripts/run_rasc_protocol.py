"""Manifest-first validation experiments. Default is dry-run, never auto-submit GPU jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ['hair','ruler','ink','vignette']


def create_manifest_atomically(path: Path, manifest: dict) -> dict:
    """Write manifest via a temp file + exclusive rename; never expose a half-written file.

    On collision, adopt the winner's manifest only after verifying the shared
    fields are identical, so parallel lanes cannot read a truncated JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2)
        try:
            os.link(tmp, path)  # atomic create; raises FileExistsError on collision
            return manifest
        except FileExistsError:
            pass
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    existing = json.loads(path.read_text())
    keys = ('stage','held_out','split_sha256','source_sha256','runs')
    if {k: existing.get(k) for k in keys} != {k: manifest.get(k) for k in keys}:
        raise ValueError('Concurrent manifests disagree')
    return existing


def experiment_configs(stage, held_out=None, selection=None):
    if stage not in ('pilot','frozen','leaveout_pilot','leaveout'):
        raise ValueError('Unknown stage')
    leaveout = stage.startswith('leaveout')
    if leaveout != (held_out is not None) or held_out is not None and held_out not in ARTIFACTS:
        raise ValueError('Leave-out stages require one valid held_out; other stages forbid it')
    types = [t for t in ARTIFACTS if t != held_out]
    if stage in ('pilot','leaveout_pilot'):
        factors = [('aug_la',0.,0.,False), ('uniform',1.,0.,False)]
        factors += [('full',g,p,True) for g in (.5,1.) for p in (.1,.5)]
        seeds = [0]
    else:
        if not selection or not selection.get('supported') or selection.get('held_out') != held_out:
            raise ValueError('A positive matching validation selection is required; never tune with held-out artifacts')
        g,p = selection['selected']['global_weight'],selection['selected']['patch_weight']
        factors = [('uniform',g,0.,False),('full',g,p,True)] if leaveout else [
            ('aug_la',0.,0.,False),('uniform',g,0.,False),('reliable',g,0.,True),('full',g,p,True)]
        seeds = [0,1,2]
    configs = []
    for seed in seeds:
        for method,g,p,reliable in factors:
            prefix = stage + (f'_no_{held_out}' if held_out else '')
            name = f'{prefix}_{method}_g{g:g}_p{p:g}_s{seed}'
            configs.append({'name':name,'method':method,'seed':seed,'epochs':15,'tau':.5,
                            'global_weight':g,'patch_weight':p,'reliable':reliable,
                            'train_artifacts':types,'selection_artifacts':types,'held_out':held_out})
    return configs


def build_manifest(stage, data, split, out, batch=16, accumulate=4, precision='fp16',
                   workers=2, held_out=None, selection=None, artifact_seeds=None):
    if batch*accumulate != 64:
        raise ValueError('Protocol requires effective batch64')
    configs = experiment_configs(stage,held_out,selection)
    artifact_seeds = artifact_seeds or ([42] if stage.endswith('pilot') else [42,43,44])
    records = []
    for config in configs:
        run_dir = Path(out)/config['name']
        train = [sys.executable,str(ROOT/'src/train.py'),'--run_name',config['name'],'--out',str(out),
                 '--data',str(data),'--split',str(split),'--epochs',str(config['epochs']),
                 '--seed',str(config['seed']),'--tau','.5','--lam',str(config['global_weight']),
                 '--patch_weight',str(config['patch_weight']),'--art_prob','1','--art_sev','mixed',
                 '--two_view','--batch',str(batch),'--accumulate',str(accumulate),'--val_batch','64',
                 '--workers',str(workers),'--lr','.001','--lora_r','8','--lora_alpha','16',
                 '--art_types',*config['train_artifacts']]
        if config['reliable']:
            train.append('--reliable')
        if precision != 'fp32':
            train.append('--'+precision)
        evaluations = []
        for seed in artifact_seeds:
            directory = run_dir if seed==artifact_seeds[0] else run_dir/f'artifact_seed{seed}'
            command = [sys.executable,str(ROOT/'src/eval_ckpt.py'),'--ckpt',str(run_dir/'best.pt'),
                       '--data',str(data),'--split',str(split),'--fold','val', '--severities',
                       *(['light','heavy'] if seed==artifact_seeds[0] else ['clean','light','heavy']),
                       '--art_seed',str(seed),'--batch','64','--workers',str(workers),
                       '--out_dir',str(directory),'--art_types',*config['selection_artifacts']]
            if precision != 'fp32':
                command.append('--'+precision)
            evaluations.append(command)
            if stage == 'leaveout':
                held_dir = run_dir/f'heldout_{held_out}_seed{seed}'
                held = [sys.executable,str(ROOT/'src/eval_ckpt.py'),'--ckpt',str(run_dir/'best.pt'),
                        '--data',str(data),'--split',str(split),'--fold','val','--severities','clean','light','heavy',
                        '--art_seed',str(seed),'--batch','64','--workers',str(workers),
                        '--out_dir',str(held_dir),'--art_types',held_out]
                if precision != 'fp32':
                    held.append('--'+precision)
                evaluations.append(held)
        # Explicit four types must match historical random1-2/2-4 type selection.
        if held_out is None:
            index = train.index('--art_types')
            del train[index:index+5]
            for command in evaluations:
                index = command.index('--art_types')
                del command[index:index+5]
        records.append({**config,'run_dir':str(run_dir),'train_command':train,'eval_commands':evaluations,
                        'heavy_condition':'heavy'+('_'+'-'.join(config['selection_artifacts']) if held_out else '')})
    source_hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in ('src','scripts') for p in (ROOT/folder).glob('*.py')}
    return {'schema':'rasc-v2','stage':stage,'held_out':held_out,'fold':'val',
            'selection':selection,'split_sha256':hashlib.sha256(Path(split).read_bytes()).hexdigest(),
            'source_sha256':source_hashes,'artifact_seeds':artifact_seeds,
            'microbatch':batch,'accumulate':accumulate,'effective_batch':64,'precision':precision,
            'runs':records,'selection_rule':{'clean_drop_max':.01,'rank':['heavy_f1','clean_f1','smaller_patch','smaller_global'],
                                           'freeze_gate':'selected heavy F1 strictly exceeds fresh uniform reference'}}


def execute_manifest(manifest, wall_budget_seconds, lane=0, lanes=1):
    """Budget includes training and val evaluation; incomplete runs never count completed.
    lanes>1 partitions runs round-robin so parallel processes share one manifest."""
    if lanes < 1 or not 0 <= lane < lanes:
        raise ValueError('Require 0<=lane<lanes')
    deadline = time.monotonic()+wall_budget_seconds
    records = manifest['runs'][lane::lanes] if lanes > 1 else manifest['runs']
    for record in records:
        directory = Path(record['run_dir'])
        if directory.exists():
            summary_file = directory/'summary.json'
            summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
            if not (summary.get('completed') and summary.get('epochs_completed') == record['epochs']):
                raise FileExistsError('Refusing incomplete existing run '+record['run_dir'])
    durations = []
    for record in records:
        directory = Path(record['run_dir'])
        summary_file = directory/'summary.json'
        if summary_file.exists():
            summary = json.loads(summary_file.read_text())
            if summary.get('completed') and summary.get('epochs_completed') == record['epochs']:
                print('SKIP completed', record['name'], flush=True)
                continue
        remaining = deadline-time.monotonic()
        if remaining <= 0 or durations and remaining < max(durations)*1.25:
            raise TimeoutError('Insufficient remaining budget for another complete15epoch run')
        start = time.monotonic()
        for command in [record['train_command']]+record['eval_commands']:
            print('RUN',json.dumps(command),flush=True)
            subprocess.run(command,check=True,timeout=max(1,deadline-time.monotonic()),
                           env={**os.environ,'PYTHONUTF8':'1'})
        summary = json.loads((Path(record['run_dir'])/'summary.json').read_text())
        if not summary.get('completed') or summary['epochs_completed'] != record['epochs']:
            raise RuntimeError('Incomplete run: '+record['name'])
        durations.append(time.monotonic()-start)
        print('COMPLETED',record['name'],'wall_seconds',durations[-1],flush=True)
    return durations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['pilot','frozen','leaveout_pilot','leaveout'],default='pilot')
    p.add_argument('--data',required=True)
    p.add_argument('--split',default=str(ROOT/'data/split.csv'))
    p.add_argument('--out',default=str(ROOT/'results/rasc_v2'))
    p.add_argument('--manifest',required=True)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--accumulate',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp16')
    p.add_argument('--held_out',choices=ARTIFACTS)
    p.add_argument('--selection')
    p.add_argument('--artifact_seeds',type=int,nargs='+')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--wall_budget_seconds',type=float,default=4*3600)
    args = p.parse_args()
    selected = json.loads(Path(args.selection).read_text()) if args.selection else None
    path = Path(args.manifest)
    if path.exists():
        # Parallel lanes share one manifest: reuse after verifying same stage/held_out.
        manifest = json.loads(path.read_text())
        if manifest.get('stage') != args.stage or manifest.get('held_out') != args.held_out:
            raise ValueError('Existing manifest is for a different stage/held_out')
    else:
        manifest = build_manifest(args.stage,args.data,args.split,args.out,args.batch,args.accumulate,
                                  args.precision,args.workers,args.held_out,selected,args.artifact_seeds)
        manifest = create_manifest_atomically(path, manifest)
    print(f"{len(manifest['runs'])} validation-only runs; manifest {path}; execute={args.execute}")
    if args.execute:
        execute_manifest(manifest,args.wall_budget_seconds,args.lane,args.lanes)


if __name__ == '__main__':
    main()
