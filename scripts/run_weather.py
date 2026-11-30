"""Independent local weather supervisor: wall time, RSS, fresh evidence, no network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
MATRIX = {'raw': (120, 32, .001), 'B0': (120, 32, .001),
          'C1': (72, 32, .001), 'C2': (120, 64, .001), 'C3': (120, 32, .0003)}
# Round 2 (docs/weather-round2-protocol.md): C1 with longer training, then one change each, or several.
_L = {'context': 72, 'units': 32, 'learning_rate': .001, 'epochs': 40, 'patience': 5,
      'time_features': False, 'change_target': False, 'layers': 1, 'dropout': 0.}
ROUND2 = {'R': {**_L, 'epochs': 10, 'patience': 3}, 'L': _L}
for _name in ['T', 'D', 'S', 'TD', 'TS', 'DS', 'TDS']:
    ROUND2[_name] = {**_L, 'time_features': 'T' in _name, 'change_target': 'D' in _name,
                     'layers': 2 if 'S' in _name else 1, 'dropout': .2 if 'S' in _name else 0.}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def supervise(command, output, seconds, memory_mb, grace_seconds=15):
    """Supervise the worker independently, including backend startup/save/evaluation."""
    start = time.monotonic()
    previous = json.loads((output/'control.json').read_text()) if (output/'control.json').exists() else {}
    prior_seconds = previous.get('wall_seconds', 0)
    remaining = max(0, seconds - prior_seconds)
    peak = previous.get('peak_tree_rss_bytes', 0)
    reason = None
    with (output/'worker.log').open('a') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                processes = [monitored] + monitored.children(recursive=True)
                rss = sum(p.memory_info().rss for p in processes if p.is_running())
                peak = max(peak, rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > memory_mb * 10**6:
                reason = 'memory'
            elif time.monotonic() - start >= remaining:
                reason = 'timeout'
            if reason:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=grace_seconds)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=5)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.1)
        returncode = child.wait()
    total = prior_seconds + time.monotonic() - start
    worker_result = json.loads((output/'result.json').read_text()) if (output/'result.json').exists() else {}
    status = worker_result.get('status', 'incomplete')
    if reason or returncode:
        status = 'incomplete'
    control = {'status': status, 'termination_reason': reason or ('worker_error' if returncode else None),
               'returncode': returncode, 'wall_seconds': total, 'peak_tree_rss_bytes': peak,
               'limits': {'cumulative_wall_seconds': seconds, 'memory_mb': memory_mb,
                          'cpu_threads': 2, 'poll_seconds': .1, 'grace_seconds': grace_seconds},
               'compute': 'local CPU; no paid compute or network operations'}
    atomic_json(output/'control.json', control)
    worker_result.update(control)
    worker_result.setdefault('official_test_scored', False)
    atomic_json(output/'result.json', worker_result)
    return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=[*MATRIX, *ROUND2], required=True)
    parser.add_argument('--seed', type=int, choices=[401, 402, 403], default=401)
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--memory-mb', type=float, default=3000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--sample-limit', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--stop-after-batches', type=int)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600 or not 0 < args.memory_mb <= 3000:
        parser.error('This stage permits at most 600 seconds and 3000 MB per run')
    round2 = ROUND2.get(args.variant)
    default_epochs = round2['epochs'] if round2 else 10
    epochs = default_epochs if args.epochs is None else args.epochs
    if not 1 <= epochs <= default_epochs:
        parser.error(f'At most {default_epochs} epochs for {args.variant}')
    if not round2 and args.seed != 401:
        parser.error('Round-1 variants use seed 401')
    if (args.sample_limit is not None or epochs != default_epochs or args.stop_after_batches) and not args.qa:
        parser.error('Partial-data/short-epoch/intentional-stop settings require --qa')
    if args.sample_limit is not None and args.sample_limit < 256:
        parser.error('QA sample limit must be at least one batch')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'outputs'):
        parser.error('Output must be inside project outputs')
    protocol = args.protocol.resolve()
    receipt = json.loads((protocol/'e2e-receipt.json').read_text())
    if not receipt.get('passed') or sha(protocol/'protocol-data.npz') != receipt['derivative_sha256']:
        raise ValueError('Protocol derivative does not match the passing E2E receipt')
    audit = json.loads((ROOT/'reports/data-audit.json').read_text())
    raw = next(r for r in audit['files'] if r['path'] == 'data/jena/jena_climate_2009_2016.csv')
    if sha(ROOT/raw['path']) != raw['sha256']:
        raise ValueError('Raw weather input hash changed')
    manifest = json.loads((ROOT/'notebooks/sources.json').read_text())
    notebook = next(r for r in manifest['files'] if r['local'] == '02_weather_lstm.ipynb')
    if sha(ROOT/'notebooks'/notebook['local']) != notebook['prepared_sha256']:
        raise ValueError('Pinned weather notebook changed')
    if round2:
        settings = {**round2, 'epochs': epochs}
    else:
        context, units, lr = MATRIX[args.variant]
        settings = {'context': context, 'units': units, 'learning_rate': lr, 'epochs': epochs,
                    'patience': 5 if args.variant == 'raw' else 3}
    config = {'variant': args.variant, **settings, 'seed': args.seed, 'batch': 256, 'qa': args.qa,
              'sample_limit': args.sample_limit, 'protocol': str(protocol),
              'protocol_data_sha256': receipt['derivative_sha256'],
              'protocol_json_sha256': sha(protocol/'protocol.json'),
              'raw_sha256': raw['sha256'], 'notebook_sha256': notebook['prepared_sha256'],
              'worker_sha256': sha(ROOT/'scripts/weather_worker.py'), 'runner_sha256': sha(__file__)}
    if args.resume:
        if json.loads((output/'config.json').read_text()) != config:
            raise ValueError('Resume configuration/provenance mismatch')
        if not (output/'state.json').exists():
            raise ValueError('No committed checkpoint available')
        if json.loads((output/'state.json').read_text())['complete']:
            raise ValueError('Already complete; preserve the existing result')
        if json.loads((output/'control.json').read_text())['wall_seconds'] >= args.seconds:
            raise ValueError('Cumulative time budget exhausted')
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output/'config.json', config)
    command = [sys.executable, '-B', str(ROOT/'scripts/weather_worker.py'), '--output', str(output)]
    if args.stop_after_batches:
        command += ['--stop-after-batches', str(args.stop_after_batches)]
    result = supervise(command, output, args.seconds, args.memory_mb)
    print(json.dumps({'output': str(output), **result}, indent=2))
    if result['returncode'] and not result['termination_reason'] in {'memory', 'timeout'}:
        sys.exit(1)


if __name__ == '__main__':
    main()
