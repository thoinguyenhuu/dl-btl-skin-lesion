"""Summarize frozen/leave-out validation runs without pooling correlated transformed images."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyze_robustness import CLASSES, probability_metrics, read_predictions

METRICS = ('macro_f1','recall_mel','balanced_accuracy','ece','mean_auroc')


def mean_std(values):
    valid = [v for v in values if v is not None]
    return {'n':len(valid),'mean':float(np.mean(valid)) if valid else None,
            'std':float(np.std(valid,ddof=1)) if len(valid)>1 else None}


def summarize(manifest_path,split):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest['stage'] not in ('frozen','leaveout') or manifest['fold']!='val':
        raise ValueError('Use a frozen or leaveout validation manifest')
    import hashlib
    if hashlib.sha256(Path(split).read_bytes()).hexdigest()!=manifest['split_sha256']:
        raise ValueError('Split hash differs from manifest')
    with open(split,newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['fold']=='val']
    ids = [r['image'] for r in rows]
    truth = np.array([CLASSES.index(r['label']) for r in rows])
    grouped = {}
    for record in manifest['runs']:
        directory = Path(record['run_dir'])
        summary = json.loads((directory/'summary.json').read_text())
        if not summary.get('completed') or summary['epochs_completed']!=record['epochs']:
            raise ValueError('Incomplete run '+record['name'])
        key = f"{record['method']}_g{record['global_weight']:g}_p{record['patch_weight']:g}"
        run = {'training_seed':record['seed'],'name':record['name'],'conditions':{}}
        for command in record['eval_commands']:
            output = Path(command[command.index('--out_dir')+1])
            seed = int(command[command.index('--art_seed')+1])
            scope = 'heldout' if output.name.startswith('heldout_') else 'seen'
            files = list(output.glob('pred_val_*.csv'))
            if len(files)<3:
                raise ValueError('Missing clean/light/heavy predictions in '+str(output))
            for file in files:
                condition = scope+'/'+file.name[len('pred_val_'):-4]
                probs = read_predictions(file,ids)
                value = probability_metrics(truth,probs)
                run['conditions'].setdefault(condition,{})[seed] = {m:value[m] for m in METRICS}
        grouped.setdefault(key,[]).append(run)
    result = {}
    for key,runs in grouped.items():
        if sorted(r['training_seed'] for r in runs)!=[0,1,2]:
            raise ValueError('Exactly seeds0,1,2 required per frozen method')
        conditions = set(runs[0]['conditions'])
        if any(set(r['conditions'])!=conditions for r in runs):
            raise ValueError('Unequal evaluation conditions across training seeds')
        aggregate = {}
        for condition in sorted(conditions):
            per_training_seed = []
            for run in runs:
                realizations = run['conditions'][condition]
                if sorted(realizations)!=sorted(manifest['artifact_seeds']):
                    raise ValueError('Missing renderer realization')
                per_training_seed.append({'training_seed':run['training_seed'],
                    'across_renderer_seeds':{m:mean_std([v[m] for v in realizations.values()]) for m in METRICS}})
            aggregate[condition] = {'per_training_seed':per_training_seed,
                'across_training_seeds_after_renderer_average':{
                    m:mean_std([r['across_renderer_seeds'][m]['mean'] for r in per_training_seed]) for m in METRICS}}
        result[key] = {'runs':runs,'summary':aggregate}
    return {'manifest':str(manifest_path),'held_out':manifest['held_out'],'methods':result,
            'uncertainty_scope':'sample SD across3training seeds; renderer seeds summarized separately. No pseudo-replicated image CI.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--out',required=True)
    args = p.parse_args()
    result = summarize(args.manifest,args.split)
    with open(args.out,'x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print('Summarized',len(result['methods']),'frozen methods')


if __name__=='__main__':
    main()
