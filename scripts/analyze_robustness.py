"""Strict paired prediction analysis; lesion-group bootstrap conditional on trained models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import compute_metrics

CLASSES = ['MEL','NV','BCC','AK','BKL','DF','VASC','SCC']
METRICS = ('macro_f1', 'recall_mel', 'balanced_accuracy')


def read_predictions(path, ids):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['image']+CLASSES:
            raise ValueError(f'{path}: expected image plus eight ordered class probabilities')
        rows = {}
        for row in reader:
            image = row['image']
            if image in rows:
                raise ValueError(f'{path}: duplicate image {image}')
            p = np.array([float(row[c]) for c in CLASSES], dtype=np.float64)
            if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
                raise ValueError(f'{path}: invalid probability row {image}')
            rows[image] = p/p.sum()
    if set(rows) != set(ids):
        raise ValueError(f'{path}: ID mismatch: missing={len(set(ids)-set(rows))}, extra={len(set(rows)-set(ids))}')
    return np.stack([rows[image] for image in ids])


def metrics(truth, pred):
    matrix = np.bincount(truth*8+pred, minlength=64).reshape(8,8)
    support = matrix.sum(1)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(8, dtype=float), where=support>0)
    denom = support + matrix.sum(0)
    f1 = np.divide(2*matrix.diagonal(), denom, out=np.zeros(8, dtype=float), where=denom>0)
    return {'n':len(truth), 'macro_f1':float(f1.mean()),
            'recall_mel':float(recall[0]) if support[0] else None,
            'balanced_accuracy':float(recall[support>0].mean()),
            'per_class':{c:{'n':int(support[i]), 'f1':float(f1[i]),
                            'recall':float(recall[i]) if support[i] else None}
                         for i,c in enumerate(CLASSES)}}


def prediction_changes(truth, clean_pred, dirty_pred):
    correct = clean_pred == truth
    harm = correct & (dirty_pred != truth)
    return {'flip_rate':float((clean_pred != dirty_pred).mean()),
            'clean_correct_count':int(correct.sum()),
            'clean_correct_to_dirty_wrong_count':int(harm.sum()),
            'clean_correct_to_dirty_wrong_rate':float(harm.sum()/correct.sum()) if correct.any() else None}
def probability_metrics(truth, probabilities):
    result = metrics(truth, probabilities.argmax(1))
    extra = compute_metrics(probabilities, truth)
    result.update(ece=extra['ece'], mean_auroc=extra['mean_auroc'] if np.isfinite(extra['mean_auroc']) else None)
    for c, value in extra['auroc'].items():
        result['per_class'][c]['auroc'] = value if np.isfinite(value) else None
    return result




def sample_group_indices(groups, rng):
    return np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])


def paired_bootstrap(truth, reference, candidate, groups, repetitions, seed):
    rng = np.random.default_rng(seed)
    samples = {c:{m:[] for m in METRICS} for c in reference}
    for _ in range(repetitions):
        indices = sample_group_indices(groups, rng)
        for condition in reference:
            a = metrics(truth[indices], reference[condition][indices])
            b = metrics(truth[indices], candidate[condition][indices])
            for metric in METRICS:
                if a[metric] is not None and b[metric] is not None:
                    samples[condition][metric].append(b[metric]-a[metric])
    return {c:{m:np.quantile(v,[.025,.975]).tolist() if v else None for m,v in values.items()}
            for c,values in samples.items()}


def lesion_groups(ids, metadata=None):
    lesions = {}
    if metadata:
        with open(metadata, newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'image','lesion_id'} <= set(reader.fieldnames or []):
                raise ValueError('metadata requires image,lesion_id')
            for row in reader:
                if row['image'] in lesions:
                    raise ValueError('Duplicate metadata image: '+row['image'])
                lesions[row['image']] = row['lesion_id'].strip()
    grouped, missing = {}, 0
    for i,image in enumerate(ids):
        lesion = lesions.get(image, '')
        if lesion:
            key = ('lesion',lesion)
        else:
            key = ('image',image)
            missing += 1
        grouped.setdefault(key, []).append(i)
    return [np.array(v, dtype=int) for v in grouped.values()], missing


def analyze(reference_dir, candidate_dir, split, fold='val', metadata=None, bootstrap=2000, seed=0, annotations=None):
    with open(split, newline='', encoding='utf-8-sig') as f:
        all_rows = list(csv.DictReader(f))
    if len({r['image'] for r in all_rows}) != len(all_rows):
        raise ValueError('Duplicate split image IDs')
    rows = [r for r in all_rows if r['fold'] == fold]
    if not rows:
        raise ValueError('Empty requested fold')
    ids = [r['image'] for r in rows]
    truth = np.array([CLASSES.index(r['label']) for r in rows])
    pattern = f'pred_{fold}_*.csv'
    files = [{p.name[len(f'pred_{fold}_'):-4]:p for p in Path(d).glob(pattern)}
             for d in (reference_dir,candidate_dir)]
    if files[0].keys() != files[1].keys() or 'clean' not in files[0] or len(files[0]) < 2:
        raise ValueError('Models need exactly matching conditions including clean and a perturbation')
    probabilities = [{c:read_predictions(p,ids) for c,p in group.items()} for group in files]
    predictions = [{c:p.argmax(1) for c,p in group.items()} for group in probabilities]
    groups, fallback = lesion_groups(ids, metadata)
    ci = paired_bootstrap(truth,*predictions,groups,bootstrap,seed)
    conditions = {}
    for condition in sorted(files[0]):
        a,b = [probability_metrics(truth,p[condition]) for p in probabilities]
        conditions[condition] = {'reference':a,'candidate':b,
                                'candidate_minus_reference':{m:b[m]-a[m] if a[m] is not None else None for m in METRICS},
                                'paired_95pct_ci':ci[condition]}
        if condition != 'clean':
            conditions[condition]['prediction_changes'] = {
                name:prediction_changes(truth,p['clean'],p[condition])
                for name,p in zip(('reference','candidate'), predictions)}
    subgroups = {}
    annotation_count = 0
    if annotations:
        index = {image:i for i,image in enumerate(ids)}
        tagged, seen = {}, set()
        with open(annotations, newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                image,artifact = row['image'],row['artifact'].strip()
                if image not in index or not artifact or (image,artifact) in seen:
                    raise ValueError('Invalid, duplicate or out-of-fold annotation')
                seen.add((image,artifact))
                tagged.setdefault(artifact,[]).append(index[image])
        annotation_count = len({image for image,_ in seen})
        for tag,indices in tagged.items():
            idx = np.array(indices)
            subgroups[tag] = {condition:{name:probability_metrics(truth[idx],p[condition][idx])
                                        for name,p in zip(('reference','candidate'),probabilities)}
                              for condition in files[0]}
    hashes = {str(path):hashlib.sha256(Path(path).read_bytes()).hexdigest()
              for path in [split]+([metadata] if metadata else [])+([annotations] if annotations else [])+
              [p for group in files for p in group.values()]}
    return {'fold':fold, 'n':len(ids), 'groups':len(groups), 'singleton_fallback_images':fallback,
            'bootstrap':{'repetitions':bootstrap,'seed':seed,'unit':'lesion group; missing ID -> image singleton',
                         'scope':'conditional on these trained models, not training-seed uncertainty',
                         'missing_class_rule':'fixed eight-class macro-F1; recall CI skips replicates with no relevant positives'},
            'evaluation_status':'exploratory: historical test/PAD already inspected' if fold=='test' else 'validation development only',
            'sha256':hashes, 'conditions':conditions, 'real_artifact_annotations':{
                'source':str(annotations) if annotations else None, 'annotated_images':annotation_count,
                'requirement':'human or public labels only; no inferred annotations', 'subgroups':subgroups}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--fold', choices=['val','test'], default='val')
    p.add_argument('--metadata')
    p.add_argument('--annotations')
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if args.bootstrap < 1:
        p.error('bootstrap must be positive')
    report = analyze(args.reference,args.candidate,args.split,args.fold,args.metadata,args.bootstrap,args.seed,args.annotations)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({c:v['candidate_minus_reference'] for c,v in report['conditions'].items()},indent=2))


if __name__ == '__main__':
    main()
