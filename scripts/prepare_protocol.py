"""Offline data/split preparation. Does not train or score any model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_notebooks(audit):
    """Only setup and data-loading cells change; upstream recipes remain intact."""
    manifest = json.loads((ROOT / 'notebooks/sources.json').read_text())
    destination = ROOT / 'notebooks/local'
    destination.mkdir(exist_ok=True)
    results = []
    for source in manifest['files']:
        original = ROOT / 'notebooks' / source['local']
        if sha(original) != source['prepared_sha256']:
            raise ValueError('Pinned notebook changed: inspect before adapting')
        notebook = json.loads(original.read_text())
        model = 'forda' if 'forda' in original.name else 'weather'
        setup = '''# Offline local reproduction. Original training recipe follows unchanged.
from pathlib import Path
from datetime import datetime, timezone
import os, hashlib
project_root = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
                    if (p / "notebooks/sources.json").is_file())
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
import keras
keras.utils.set_random_seed(401)
os.environ["KERAS_HOME"] = str(project_root / "data/keras-cache")
runtime_dir = project_root / "outputs" / ("REPLACE-baseline-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
runtime_dir.mkdir(parents=True, exist_ok=False)
os.chdir(runtime_dir)
def verified_data(relative, expected):
    path = project_root / relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Data hash changed"
    return str(path)
print("Runtime:", runtime_dir)
print("Full training is not time-capped. Review the runtime plan before Run All.")
'''.replace('REPLACE', model)
        notebook['cells'][1]['source'] = setup.splitlines(keepends=True)
        hashes = {r['path']: r['sha256'] for r in audit['files']}
        if model == 'forda':
            i = 4
            cell = ''.join(notebook['cells'][i]['source'])
            start = cell.index('root_url = ')
            end = cell.index('x_train = x_train.reshape')
            replacement = '\n'.join(f'{x}, {y} = readucr(verified_data("data/forda/FordA_{split}.tsv", "{hashes[f"data/forda/FordA_{split}.tsv"]}"))' for x,y,split in [('x_train','y_train','TRAIN'),('x_test','y_test','TEST')])
            cell = cell[:start] + replacement + '\n\n' + cell[end:]
        else:
            i = 6
            path = 'data/jena/jena_climate_2009_2016.csv'
            cell = f'csv_path = verified_data("{path}", "{hashes[path]}")\ndf = pd.read_csv(csv_path)\n'
        notebook['cells'][i]['source'] = cell.splitlines(keepends=True)
        target = destination / original.name
        target.write_text(json.dumps(notebook, indent=1) + '\n')
        results.append({'original': str(original.relative_to(ROOT)), 'local': str(target.relative_to(ROOT)), 'original_sha256': sha(original), 'local_sha256': sha(target), 'modified_cells': [1,i]})
    (destination / 'sources.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output.exists():
        raise ValueError('Use a fresh project outputs directory')
    audit = json.loads((ROOT / 'reports/data-audit.json').read_text())
    for row in audit['files']:
        if sha(ROOT / row['path']) != row['sha256']:
            raise ValueError(f'Data hash changed: {row["path"]}')
    output.mkdir(parents=True)
    raw = pd.read_csv(ROOT / 'data/jena/jena_climate_2009_2016.csv')
    features = audit['jena']['selected_features']
    times = pd.to_datetime(raw['Date Time'], format='%d.%m.%Y %H:%M:%S')
    # Retain first occurrence in original file order, then sort chronologically.
    dedup = ~times.duplicated(keep='first')
    frame = raw.loc[dedup, features].copy()
    frame.index = pd.DatetimeIndex(times[dedup])
    frame = frame.sort_index().replace(-9999, np.nan)
    if not np.isfinite(frame.to_numpy()[~np.isnan(frame.to_numpy())]).all():
        raise ValueError('Unexpected nonfinite weather value')
    # Hourly grid anchored to the original first timestamp, no interpolation.
    hourly_index = pd.date_range(frame.index.min(), frame.index.max(), freq='h')
    hourly = frame.reindex(hourly_index)
    x = hourly.to_numpy(dtype='float64')
    t = hourly.index.to_numpy(dtype='datetime64[ns]').astype('int64')
    train_end = np.datetime64('2014-01-01', 'ns').astype('int64')
    test_start = np.datetime64('2015-01-01', 'ns').astype('int64')
    mean = np.nanmean(x[t < train_end], axis=0)
    std = np.nanstd(x[t < train_end], axis=0)
    # Common eligible anchors for 72, 120 and 168 hourly observations.
    anchors = np.arange(167, len(x)-12)
    bad = ~np.isfinite(x).all(axis=1)
    prefix = np.r_[0, np.cumsum(bad)]
    good = (prefix[anchors+1]-prefix[anchors-167] == 0) & np.isfinite(x[anchors+12, 1])
    anchors = anchors[good]
    target_times = t[anchors+12]
    weather = {'train': anchors[target_times < train_end], 'validation': anchors[(target_times >= train_end) & (target_times < test_start)], 'test': anchors[target_times >= test_start]}
    forda = np.loadtxt(ROOT / 'data/forda/FordA_TRAIN.tsv', delimiter='\t')
    rng = np.random.default_rng(401)
    train, validation = [], []
    for label in [-1, 1]:
        ids = rng.permutation(np.flatnonzero(forda[:,0] == label))
        n = int(np.ceil(len(ids)*.2))
        validation.extend(ids[:n]); train.extend(ids[n:])
    arrays = dict(time_ns=t, weather_features=x, mean=mean, std=std, forda_train=np.sort(train), forda_validation=np.sort(validation))
    arrays.update({'weather_'+k:v for k,v in weather.items()})
    np.savez_compressed(output / 'protocol-data.npz', **arrays)
    report = {'protocol_version': 1, 'seed': 401, 'raw_data_modified': False, 'official_test_scored': False,
              'source_hashes': {r['path']:r['sha256'] for r in audit['files']},
              'weather': {'feature_names':features,'raw_rows':len(raw),'duplicate_rows_dropped':int((~dedup).sum()),'hourly_rows':len(x),'grid_start':str(hourly.index[0]),'grid_end':str(hourly.index[-1]),'hourly_rows_with_missing_features':int(bad.sum()),'excluded_common_windows':int(len(x)-12-167-len(anchors)), 'forecast_hours':12,'contexts_observations':[72,120,168],'target_train_before':'2014-01-01','target_validation_before':'2015-01-01','counts':{k:len(v) for k,v in weather.items()},'normalization':'per-feature mean/std of finite hourly values strictly before 2014-01-01','normalization_mean':mean.tolist(),'normalization_std':std.tolist(),'missing_policy':'no imputation; drop windows with incomplete sampled inputs or missing temperature target'},
              'forda': {'train_count':len(train),'validation_count':len(validation),'split':'seeded stratified 80/20 from official TRAIN only; sorted original row indices saved'},
              'notebooks':local_notebooks(audit)}
    (output / 'protocol.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output':str(output),'weather_counts':report['weather']['counts'],'forda':report['forda']},indent=2))


if __name__ == '__main__':
    main()
