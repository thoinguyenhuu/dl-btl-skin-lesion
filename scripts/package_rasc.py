"""Package code, tests, frozen split and official metadata; never images or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from run_rasc_protocol import experiment_configs

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--dataset_id',default='nguyenhuuthoi/dl-btl-rasc-v2-code')
    p.add_argument('--selection', help='Positive all-artifact pilot selection for the frozen stage')
    args = p.parse_args()
    selection_path = Path(args.selection) if args.selection else None
    if selection_path:
        experiment_configs('frozen', selection=json.loads(selection_path.read_text()))
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    files = [p for directory in ('src','scripts','tests') for p in (ROOT/directory).glob('*.py')]
    files += [ROOT/'data/split.csv', ROOT/'data/isic2019_256/ISIC_2019_Training_Metadata.csv',
              ROOT/'requirements.txt', ROOT/'infra/kaggle_kernels/rasc_v2_pilot/run.py']
    entries = {str(path.relative_to(ROOT)).replace('\\','/'): path for path in files}
    if selection_path:
        entries['selection.json'] = selection_path
    bundle = {'schema':'rasc-v2', 'dataset_id':args.dataset_id,
              'stage':'frozen' if selection_path else 'pilot',
              'files':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in entries.items()}}
    if selection_path:
        bundle['selection_file'] = 'selection.json'
    with zipfile.ZipFile(out/'rasc_v2_code.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,path in entries.items():
            archive.write(path,'rasc_v2_code/'+name)
        archive.writestr('rasc_v2_code/rasc_bundle.json',json.dumps(bundle,indent=2))
    (out/'dataset-metadata.json').write_text(json.dumps({
        'title':'DL BTL RASC v2 private reproducible code','id':args.dataset_id,
        'licenses':[{'name':'CC-BY-NC-4.0'}]},indent=2),encoding='utf-8')
    print(json.dumps({'files':len(entries),'bytes':(out/'rasc_v2_code.zip').stat().st_size,
                      'zip_sha256':hashlib.sha256((out/'rasc_v2_code.zip').read_bytes()).hexdigest()},indent=2))


if __name__ == '__main__':
    main()
