"""Download and inspect the instructor-linked FordA/Jena sources, without training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REPORT = ROOT / 'reports/data-audit.json'
RESERVE = 8 * 1024**3

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def fetch(url, path, limit):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < RESERVE + limit:
        raise RuntimeError('Insufficient free space to preserve 8 GiB reserve')
    part = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent':'CMPE401-course-setup'})
    with urllib.request.urlopen(request, timeout=60) as response, part.open('wb') as target:
        total = 0
        while chunk := response.read(1024**2):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f'Download exceeds bound: {path.name}')
            target.write(chunk)
    part.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Verify existing files only; no network')
    args = parser.parse_args()
    if REPORT.exists():
        report = json.loads(REPORT.read_text())
        for item in report['files']:
            path = ROOT / item['path']
            if digest(path) != item['sha256']:
                raise RuntimeError(f'File changed: {path}')
        print('Verified cached dataset hashes:', REPORT)
        return
    if args.check:
        raise RuntimeError('Data is not prepared; run scripts/prepare_data.py first')
    import numpy as np
    import pandas as pd
    metadata = DATA / 'forda/source-revision.json'
    fetch('https://api.github.com/repos/hfawaz/cd-diagram/commits/master', metadata, 2*1024**2)
    revision = json.loads(metadata.read_text())['sha']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Invalid source revision')
    files = []
    for split in ['TRAIN','TEST']:
        url = f'https://raw.githubusercontent.com/hfawaz/cd-diagram/{revision}/FordA/FordA_{split}.tsv'
        path = DATA / f'forda/FordA_{split}.tsv'
        fetch(url,path,40*1024**2)
        files.append({'path':str(path.relative_to(ROOT)), 'url':url, 'sha256':digest(path), 'bytes':path.stat().st_size})
    url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip'
    archive = DATA / 'jena/jena_climate_2009_2016.csv.zip'
    fetch(url,archive,40*1024**2)
    csv_path = archive.with_suffix('')
    if not csv_path.exists():
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo(csv_path.name)
            if info.is_dir() or info.file_size > 80*1024**2:
                raise ValueError('Unexpected weather CSV archive member')
            # Read only the named CSV into a fixed destination; never extract arbitrary paths.
            with z.open(info) as source, csv_path.open('wb') as target:
                shutil.copyfileobj(source,target)
    for path in [archive,csv_path]:
        files.append({'path':str(path.relative_to(ROOT)), 'url':url, 'sha256':digest(path), 'bytes':path.stat().st_size})
    forda = {}
    for split,expected in [('TRAIN',3601),('TEST',1320)]:
        values = np.loadtxt(DATA/f'forda/FordA_{split}.tsv',delimiter='\t')
        assert values.shape == (expected,501),values.shape
        assert np.isfinite(values).all()
        labels,counts=np.unique(values[:,0],return_counts=True)
        assert set(labels)=={-1,1}
        forda[split.lower()]={'rows':expected,'features':500,'labels':{str(int(k)):int(v) for k,v in zip(labels,counts)}}
    frame = pd.read_csv(csv_path)
    columns=['p (mbar)','T (degC)','VPmax (mbar)','VPdef (mbar)','sh (g/kg)','rho (g/m**3)','wv (m/s)']
    assert 400000 < len(frame) < 500000 and len(frame.columns)==15
    assert np.isfinite(frame[columns].to_numpy()).all()
    dates = pd.to_datetime(frame['Date Time'],format='%d.%m.%Y %H:%M:%S')
    delta=dates.diff().dropna().dt.total_seconds()
    jena={'rows':len(frame),'columns':list(frame.columns),'selected_features':columns,'training_boundary_row':int(.715*len(frame)),
          'duplicate_timestamps':int(dates.duplicated().sum()),'non_increasing_steps':int((delta<=0).sum()),
          'non_10_minute_steps':int((delta!=600).sum()),'selected_feature_minus9999_counts':{c:int((frame[c]==-9999).sum()) for c in columns}}
    report={'source':'Instructor-linked Keras examples','forda_source_revision':revision,'files':files,'forda':forda,'jena':jena,
            'raw_data_modified':False,'checksum_note':'Locally recorded integrity hashes; no independent publisher checksum verified.',
            'test_labels_inspected_for_schema_only':True,'test_performance_measured':False}
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'forda':forda,'jena':jena,'report':str(REPORT)},indent=2))

if __name__=='__main__':
    main()
