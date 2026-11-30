"""Round-2 weather suite: run candidates one at a time, screen changes, freeze the selection.

Rules are in docs/weather-round2-protocol.md. Development data only; no 2026 data is read here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'outputs/protocol-20260926T181423583378Z'
SEEDS = [401, 402, 403]
C1_DEVELOPMENT_MAE = 2.068395623386085
ORDER = ['R', 'L', 'T', 'D', 'S', 'K']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def result(suite, name, seed):
    path = suite/f'{name}-{seed}'/'result.json'
    return json.loads(path.read_text()) if path.exists() else None


def run(suite, name, variant, seed):
    done = result(suite, name, seed)
    if done and done['status'] in {'complete', 'incomplete'}:
        return done
    command = [sys.executable, '-B', str(ROOT/'scripts/run_weather.py'), '--protocol', str(PROTOCOL),
               '--output', str(suite/f'{name}-{seed}'), '--variant', variant, '--seed', str(seed),
               '--seconds', '600', '--memory-mb', '3000']
    subprocess.run(command, check=True)
    done = result(suite, name, seed)
    mae = done.get('development_metrics', {}).get('mae_celsius')
    print(json.dumps({'run': f'{name}-{seed}', 'status': done['status'], 'mae': mae,
                      'epochs': done.get('completed_epochs'), 'selected': done.get('selected_epoch'),
                      'seconds': round(done['wall_seconds'], 1)}), flush=True)
    return done


def maes(suite, name):
    runs = [result(suite, name, seed) for seed in SEEDS]
    if not all(r and r['status'] == 'complete' for r in runs):
        return None
    return [r['development_metrics']['mae_celsius'] for r in runs]


def screen(suite):
    base = maes(suite, 'L')
    verdicts = {}
    for name in ['T', 'D', 'S']:
        values = maes(suite, name)
        verdicts[name] = bool(values is not None and np.mean(values) < np.mean(base) and \
            sum(v < b for v, b in zip(values, base)) >= 2)
    return verdicts


def averaged(suite, name):
    target, predictions = None, []
    for seed in SEEDS:
        with np.load(suite/f'{name}-{seed}'/'development-predictions.npz') as d:
            if target is None:
                target = d['target_celsius']
            np.testing.assert_array_equal(d['target_celsius'], target)
            predictions.append(d['prediction_celsius'].astype('float64'))
    return float(np.mean(np.abs(np.mean(predictions, axis=0)-target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['screen', 'combine', 'freeze'])
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    assert suite.is_relative_to(ROOT/'outputs')
    suite.mkdir(exist_ok=True)
    if args.stage == 'screen':
        first = run(suite, 'R', 'R', 401)
        drift = abs(first['development_metrics']['mae_celsius']-C1_DEVELOPMENT_MAE)
        if drift > .001:
            raise SystemExit(f'R seed 401 misses C1 by {drift:.4f} °C; stop and find the cause')
        for name in ['R', 'L', 'T', 'D', 'S']:
            for seed in SEEDS:
                run(suite, name, name, seed)
        print(json.dumps({'helps': screen(suite)}))
    elif args.stage == 'combine':
        helping = [name for name, ok in screen(suite).items() if ok]
        if len(helping) < 2:
            raise SystemExit(f'K does not run: changes that help = {helping}')
        for seed in SEEDS:
            run(suite, 'K', ''.join(helping), seed)
    else:
        verdicts = screen(suite)
        candidates = ['R', 'L'] + [n for n, ok in verdicts.items() if ok] + (['K'] if (suite/'K-401').exists() else [])
        means = {name: maes(suite, name) for name in candidates}
        means = {name: round(float(np.mean(v)), 4) for name, v in means.items() if v is not None}
        winner = min(means, key=lambda name: (means[name], ORDER.index(name)))
        runs = []
        for path in sorted(suite.glob('*-40[123]')):
            r = json.loads((path/'result.json').read_text())
            entry = {'run': path.name, 'status': r['status'], 'config_sha256': sha(path/'config.json'),
                     'result_sha256': sha(path/'result.json'), 'wall_seconds': r['wall_seconds'],
                     'completed_epochs': r.get('completed_epochs'), 'selected_epoch': r.get('selected_epoch')}
            if r['status'] == 'complete':
                entry.update(development_mae_celsius=r['development_metrics']['mae_celsius'],
                             checkpoint=str(path/r['selected_checkpoint']),
                             checkpoint_sha256=r['selected_checkpoint_sha256'])
            runs.append(entry)
        freeze = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                  'protocol': 'docs/weather-round2-protocol.md',
                  'protocol_sha256': sha(ROOT/'docs/weather-round2-protocol.md'),
                  'helps': verdicts, 'candidate_mean_development_mae_celsius': means, 'winner': winner,
                  'winner_variant': json.loads((suite/f'{winner}-401'/'config.json').read_text())['variant'],
                  'deployed': f'{winner} seeds 401, 402 and 403, °C predictions averaged after any change target is added back',
                  'deployed_development_mae_celsius': averaged(suite, winner),
                  'R_average_development_mae_celsius': averaged(suite, 'R'),
                  'C1_development_mae_celsius': C1_DEVELOPMENT_MAE,
                  'runs': runs, 'year_2026_downloaded': False, 'further_tuning': False}
        path = suite/'selection-freeze.json'
        with path.open('x') as stream:
            stream.write(json.dumps(freeze, indent=2) + '\n')
        print(json.dumps({k: freeze[k] for k in ['helps', 'candidate_mean_development_mae_celsius', 'winner',
                                                  'deployed_development_mae_celsius',
                                                  'R_average_development_mae_celsius']}, indent=2))


if __name__ == '__main__':
    main()
