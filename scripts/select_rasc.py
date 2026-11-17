"""Choose only from completed validation pilots; retain negative outcomes explicitly."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyze_robustness import metrics, read_predictions


def choose_candidate(reference, candidates):
    eligible = [c for c in candidates if c['clean'] >= reference['clean']-.01-1e-12]
    eligible.sort(key=lambda c:(-c['heavy'],-c['clean'],c['patch_weight'],c['global_weight']))
    selected = eligible[0] if eligible else None
    supported = selected is not None and selected['heavy'] > reference['heavy']
    return {'reference':reference,'selected':selected,'supported':supported,
            'reason':'heavy validation improves within clean margin' if supported else
                     'no heavy validation improvement within clean margin',
            'clean_margin':.01,'candidates':candidates}


def select(manifest_path, split):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest['stage'] not in ('pilot','leaveout_pilot') or manifest['fold'] != 'val':
        raise ValueError('Selection only accepts validation pilot manifests')
    import hashlib
    if hashlib.sha256(Path(split).read_bytes()).hexdigest() != manifest['split_sha256']:
        raise ValueError('Split differs from preregistered manifest')
    with open(split,newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['fold']=='val']
    ids = [r['image'] for r in rows]
    classes = ['MEL','NV','BCC','AK','BKL','DF','VASC','SCC']
    truth = np.array([classes.index(r['label']) for r in rows])
    candidates,reference,observations = [],None,[]
    for record in manifest['runs']:
        run = Path(record['run_dir'])
        summary = json.loads((run/'summary.json').read_text())
        config = json.loads((run/'config.json').read_text())
        if not summary.get('completed') or summary['epochs_completed'] != record['epochs']:
            raise ValueError('Incomplete pilot: '+record['name'])
        if config['split_sha256'] != manifest['split_sha256']:
            raise ValueError('Pilot split hash mismatch')
        if any(config['source_sha256'].get(Path(k).name) != v
               for k,v in manifest['source_sha256'].items() if k.startswith('src/')):
            raise ValueError('Pilot source differs from manifest')
        values = {}
        for condition in ('clean',record['heavy_condition']):
            probs = read_predictions(run/f'pred_val_{condition}.csv',ids)
            values['clean' if condition=='clean' else 'heavy'] = metrics(truth,probs.argmax(1))['macro_f1']
        observed = {**values,'name':record['name'],'global_weight':record['global_weight'],
                    'patch_weight':record['patch_weight']}
        observations.append(observed)
        if record['method']=='uniform':
            reference = observed
        elif record['method']=='full':
            candidates.append(observed)
    if reference is None or len(candidates)!=4:
        raise ValueError('Expected fresh uniform reference and four full-method candidates')
    return {**choose_candidate(reference,candidates),'held_out':manifest['held_out'],
            'manifest':str(manifest_path),'observations':observations,
            'scope':'validation development, not final generalization evidence'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--out',required=True)
    args = p.parse_args()
    result = select(args.manifest,args.split)
    with open(args.out,'x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
