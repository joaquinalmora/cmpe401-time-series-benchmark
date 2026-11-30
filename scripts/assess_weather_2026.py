"""One-time 2026 test of the round-2 weather selection (docs/weather-round2-protocol.md).

download: fetch the station's rolling 2026 archive once, after the selection freeze, and audit it without forecasts.
assess: claim the one-time test, then score every predeclared method on the same 2026 targets.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from run_weather_transfer import calendar_bootstrap, design  # noqa: E402
from weather_worker import time_features  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLUMNS = ['p (mbar)', 'T (degC)', 'VPmax (mbar)', 'VPdef (mbar)', 'sh (g/kg)', 'rho (g/m**3)', 'wv (m/s)']
URL = 'https://www.bgc-jena.mpg.de/wetter/mpi_roof.zip'
PROTOCOL = ROOT/'outputs/protocol-20260926T181423583378Z'
OCTOBER = ROOT/'outputs/weather-experiments-20261003T034110177251Z/selection-freeze.json'
RIDGE = ROOT/'outputs/weather-transfer-ridge-20261015/ridge.npz'
RIDGE_SHA256 = '798b85661a7b654771a8b6c70c144bfc7bad06abbe343cfa225a9ed9bbb9a841'
CSV_2025 = ROOT/'data/weather-transfer-2025-20261015/mpi_roof_2025.csv'
CLAIM = ROOT/'outputs/weather-2026.claim'
SEEDS = [401, 402, 403]
HOUR = 3600*10**9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(csv):
    raw = pd.read_csv(csv, encoding='latin-1')
    return raw, pd.DatetimeIndex(pd.to_datetime(raw['Date Time'], format='%d.%m.%Y %H:%M:%S'))


def radiation_peak_hour(raw, times):
    column = next(c for c in raw.columns if c.startswith('SWDR'))
    series = pd.Series(raw[column].to_numpy(dtype='float64'), index=times)
    series = series[~series.index.duplicated()].replace(-9999, np.nan).dropna()
    return float(np.median([t.hour for t in series.groupby(series.index.date).idxmax()]))


def audit(csv, reference):
    """Schema, cadence, duplicates, sentinels and the clock check; no forecast is made."""
    raw, times = read(csv)
    ref_raw, ref_times = read(reference)
    unique = times[~times.duplicated()].sort_values()
    steps = np.diff(unique.as_unit('s').asi8)
    peak, ref_peak = radiation_peak_hour(raw, times), radiation_peak_hour(ref_raw, ref_times)
    header_matches = list(raw.columns) == list(ref_raw.columns)
    return {'header': list(raw.columns), 'header_matches_2025': header_matches, 'rows': len(raw),
            'first_timestamp': str(unique[0]), 'last_timestamp': str(unique[-1]),
            'duplicate_timestamps': int(times.duplicated().sum()),
            'non600second_steps': int(np.sum(steps != 600)),
            'sentinel_values': int((raw[COLUMNS] == -9999).to_numpy().sum()),
            'missing_values': int(raw[COLUMNS].isna().to_numpy().sum()),
            'radiation_peak_median_hour': peak, 'radiation_peak_median_hour_2025': ref_peak,
            'radiation_peak_hour_matches': peak == ref_peak,
            'forecast_errors_inspected': False,
            'passed': header_matches and peak == ref_peak}


def prepare(csv, mean, std):
    """The 2025 preparation, on 2026's hourly :10 grid up to the last :10 timestamp in the file."""
    raw, times = read(csv)
    frame = raw[COLUMNS].copy()
    frame.index = times
    frame = frame.loc[~frame.index.duplicated(keep='first')].sort_index().replace(-9999, np.nan)
    last = frame.index[frame.index.minute == 10].max()
    grid = pd.date_range('2026-01-01 00:10', last, freq='h')
    values = frame.reindex(grid).to_numpy(dtype=np.float64)
    time_ns = grid.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    anchors = np.arange(167, len(values)-12)
    bad = ~np.isfinite(values).all(1)
    prefix = np.r_[0, np.cumsum(bad)]
    anchors = anchors[(prefix[anchors+1]-prefix[anchors-167] == 0) & np.isfinite(values[anchors+12, 1])]
    targets = time_ns[anchors+12]
    assert np.all(targets-time_ns[anchors] == 12*HOUR)
    return {'weather_features': values, 'features': ((values-mean)/std).astype(np.float32), 'time_ns': time_ns,
            'anchors': anchors, 'target_time_ns': targets, 'target_temperature': values[anchors+12, 1]}


def forecast(keras, checkpoint, data, mean, std):
    config = json.loads((Path(checkpoint).parent/'config.json').read_text())
    model = keras.models.load_model(checkpoint, compile=False)
    offsets = np.arange(-config['context']+1, 1)
    clock = time_features(data['time_ns']) if config.get('time_features') else None
    out = []
    for start in range(0, len(data['anchors']), 512):
        ids = data['anchors'][start:start+512]
        x = data['features'][ids[:, None]+offsets]
        if clock is not None:
            x = np.concatenate([x, clock[ids[:, None]+offsets]], axis=2)
        assert np.isfinite(x).all()
        p = model(x, training=False).numpy()[:, 0].astype('float64')
        if config.get('change_target'):
            p = p + data['features'][ids, 1]
        out.append(p)
    del model
    keras.backend.clear_session()
    return np.concatenate(out)*std[1]+mean[1]


def assess(freeze_path, csv, audit_result, claim_path, output):
    assert audit_result['passed'], 'The 2026 audit did not pass'
    freeze = json.loads(Path(freeze_path).read_text())
    runs = {r['run']: r for r in freeze['runs']}
    winner = freeze['winner']
    chosen = {f'{winner}-{s}': runs[f'{winner}-{s}'] for s in SEEDS} | {f'R-{s}': runs[f'R-{s}'] for s in SEEDS}
    for entry in chosen.values():
        assert entry['status'] == 'complete' and sha(entry['checkpoint']) == entry['checkpoint_sha256']
    october = json.loads(OCTOBER.read_text())
    for entry in october['runs']:
        if entry['variant'] in {'C1', 'B0'}:
            path = OCTOBER.parent/entry['variant']/entry['selected_checkpoint']
            assert sha(path) == entry['selected_checkpoint_sha256']
            chosen[entry['variant']] = {'checkpoint': str(path)}
    assert sha(RIDGE) == RIDGE_SHA256
    with Path(claim_path).open('x') as stream:
        stream.write(json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(), 'freeze': str(freeze_path),
                                 'freeze_sha256': sha(freeze_path), 'csv_sha256': sha(csv), 'output': str(output),
                                 'scope': 'one-time 2026 test; no retry or retuning'}, indent=2) + '\n')
    Path(output).mkdir(parents=True, exist_ok=True)
    with np.load(PROTOCOL/'protocol-data.npz') as d:
        mean, std = d['mean'], d['std']
    data = prepare(csv, mean, std)
    anchors, truth, times = data['anchors'], data['target_temperature'], data['target_time_ns']
    predictions = {'persistence': data['weather_features'][anchors, 1],
                   'daily_seasonal': data['weather_features'][anchors-12, 1]}
    with np.load(RIDGE) as d:
        predictions['ridge'] = (design(data['features'], anchors)@d['coef']+float(d['intercept']))*std[1]+mean[1]
    os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    for name, entry in chosen.items():
        predictions[name] = forecast(keras, entry['checkpoint'], data, mean, std)
    predictions['deployed'] = np.mean([predictions[f'{winner}-{s}'] for s in SEEDS], axis=0)
    predictions['R_average'] = np.mean([predictions[f'R-{s}'] for s in SEEDS], axis=0)
    np.savez_compressed(Path(output)/'targets.npz', target_time_ns=times, truth=truth)
    metrics, errors = {}, {}
    months = pd.DatetimeIndex(times).month
    for name, values in predictions.items():
        assert values.shape == truth.shape and np.isfinite(values).all()
        np.savez_compressed(Path(output)/f'predictions-{name}.npz', prediction=values, target_time_ns=times)
        errors[name] = np.abs(values-truth)
        metrics[name] = {'mae_celsius': float(errors[name].mean()),
                         'rmse_celsius': float(np.sqrt(np.mean((values-truth)**2))),
                         'bias_celsius': float(np.mean(values-truth)),
                         'monthly_mae_celsius': {int(m): float(errors[name][months == m].mean()) for m in np.unique(months)}}
    pairs = {'deployed_minus_C1': ('deployed', 'C1'), 'R_average_minus_C1': ('R_average', 'C1'),
             'deployed_minus_R_average': ('deployed', 'R_average'), 'deployed_minus_ridge': ('deployed', 'ridge')}
    comparisons = {key: calendar_bootstrap(times, errors[a]-errors[b]) for key, (a, b) in pairs.items()}
    grid_hours = (times[-1]-times[0])//HOUR+1
    result = {'status': 'complete', 'winner': winner, 'methods': list(predictions), 'metrics': metrics,
              'comparisons': comparisons, 'practical_margin_celsius': .05,
              'coverage': {'targets': len(times), 'first_target': str(pd.Timestamp(times[0])),
                           'last_target': str(pd.Timestamp(times[-1])),
                           'hours_without_a_target': int(grid_hours-len(times))},
              'freeze_sha256': sha(freeze_path), 'csv_sha256': sha(csv), 'claim': str(claim_path),
              'historical_final_rescored': False, 'retuned_on_2026': False}
    (Path(output)/'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['download', 'assess', 'worker'])
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    freeze = args.suite.resolve()/'selection-freeze.json'
    if not freeze.exists():
        raise SystemExit('No selection freeze; 2026 data stays untouched')
    if args.stage == 'download':
        folder = ROOT/'data'/('weather-2026-' + datetime.now(timezone.utc).strftime('%Y%m%d'))
        folder.mkdir()
        retrieved = datetime.now(timezone.utc).isoformat()
        payload = urllib.request.urlopen(URL, timeout=120).read()
        (folder/'mpi_roof.zip').write_bytes(payload)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()
            assert len(names) == 1 and names[0].endswith('.csv'), names
            (folder/'mpi_roof_2026.csv').write_bytes(archive.read(names[0]))
        report = {'archive_url': URL, 'retrieved_utc': retrieved, 'archive_member': names[0],
                  'archive_sha256': sha(folder/'mpi_roof.zip'), 'csv_sha256': sha(folder/'mpi_roof_2026.csv'),
                  'selection_freeze_sha256': sha(freeze), **audit(folder/'mpi_roof_2026.csv', CSV_2025)}
        (folder/'source-audit.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v for k, v in report.items() if k != 'header'}, indent=2))
        return
    folder = args.data.resolve()
    report = json.loads((folder/'source-audit.json').read_text())
    assert sha(folder/'mpi_roof_2026.csv') == report['csv_sha256']
    if args.stage == 'worker':
        assess(freeze, folder/'mpi_roof_2026.csv', report, CLAIM, args.output)
        return
    from run_weather import supervise
    output = ROOT/'outputs'/('weather-2026-assessment-' + datetime.now(timezone.utc).strftime('%Y%m%d'))
    output.mkdir()
    command = [sys.executable, '-B', __file__, 'worker', '--suite', str(args.suite.resolve()),
               '--data', str(folder), '--output', str(output)]
    control = supervise(command, output, 300, 3000)
    print(json.dumps(control, indent=2))
    if control['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
