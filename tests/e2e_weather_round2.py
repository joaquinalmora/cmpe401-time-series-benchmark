"""E2E acceptance for round-2 weather options: time inputs, change target, stacked layers, seeds."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2',
                  OMP_NUM_THREADS='2', TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / ('weather-round2-e2e-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir()
PROTOCOL = ROOT / 'outputs/protocol-20260926T181423583378Z'
RUNNER = ROOT / 'scripts/run_weather.py'
WORKER = ROOT / 'scripts/weather_worker.py'
# Round-1 QA B0 run made before the round-2 changes; its history must not move.
ROUND1_QA = ROOT / 'outputs/weather-e2e-20261003T033906471230Z/whole/result.json'


def run(name, variant, extra=(), resume=False, seed=401):
    output = OUT / name
    command = [sys.executable, '-B', str(RUNNER), '--protocol', str(PROTOCOL), '--output', str(output),
               '--variant', variant, '--seed', str(seed), '--seconds', '120', '--memory-mb', '2000',
               '--sample-limit', '512', '--epochs', '2', '--qa']
    if resume:
        command += ['--resume']
    command += list(extra)
    result = subprocess.run(command, timeout=150, capture_output=True, text=True)
    (OUT / (name + ('-resume' if resume else '') + '.log')).write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads((output / 'result.json').read_text())


checks = []

# 1. Round-1 behaviour is unchanged by the new options.
b0 = run('B0', 'B0')
assert b0['history'] == json.loads(ROUND1_QA.read_text())['history'], 'Round-1 B0 trajectory changed'
checks.append('round-1 B0 QA history identical to the October run')

# 2. Time inputs: correct phases from naive timestamps, 11 inputs per step.
spec = importlib.util.spec_from_file_location('weather_worker', WORKER)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
stamps = np.array(['2014-06-21T06:10', '2014-06-21T18:10', '2015-06-21T06:10'], dtype='datetime64[ns]').astype('int64')
phases = worker.time_features(stamps)
assert phases.shape == (3, 4) and phases.dtype == np.float32
hour = 2 * np.pi * (6 + 10 / 60) / 24
np.testing.assert_allclose(phases[0, :2], [np.sin(hour), np.cos(hour)], atol=1e-6)
np.testing.assert_allclose(phases[1, :2], -phases[0, :2], atol=1e-6)  # 12 hours later is half a cycle
np.testing.assert_allclose(phases[0, 2:], phases[2, 2:], atol=5e-3)  # same date a year later (365 vs 365.2425 days)
t = run('T', 'T')
import keras
model = keras.models.load_model(OUT / 'T' / t['selected_checkpoint'], compile=False)
assert model.input_shape == (None, 72, 11)
checks.append('hour-of-day and day-of-year sine/cosine inputs, 11 per step')

# 3. Change target: exported predictions are the model's change plus the last observed temperature.
d = run('D', 'D')
model = keras.models.load_model(OUT / 'D' / d['selected_checkpoint'], compile=False)
with np.load(PROTOCOL / 'protocol-data.npz') as data:
    mean, std = data['mean'], data['std']
    features = ((data['weather_features'] - mean) / std).astype('float32')
    dev = data['weather_validation'][:512]
x = features[dev[:, None] + np.arange(-71, 1)]
expected = (model(x, training=False).numpy()[:, 0] + features[dev, 1]) * std[1] + mean[1]
target = features[dev + 12, 1] * std[1] + mean[1]
with np.load(OUT / 'D' / 'development-predictions.npz') as exported:
    np.testing.assert_allclose(exported['prediction_celsius'], expected, rtol=0, atol=1e-4)
    np.testing.assert_allclose(exported['target_celsius'], target, atol=1e-4)
    mae = float(np.mean(np.abs(exported['prediction_celsius'] - target)))
assert abs(mae - d['development_metrics']['mae_celsius']) < 1e-3
checks.append('change target adds the last temperature back before scoring')

# 4. Stacked layers with dropout; combined variant uses every change.
s = run('S', 'S')
model = keras.models.load_model(OUT / 'S' / s['selected_checkpoint'], compile=False)
kinds = [layer.__class__.__name__ for layer in model.layers]
assert kinds.count('LSTM') == 2 and 'Dropout' in kinds
tds = run('TDS', 'TDS')
config = tds['configuration']
assert config['time_features'] and config['change_target'] and config['layers'] == 2 and config['dropout'] == .2
checks.append('two LSTM layers with dropout; combined variant carries all three changes')

# 5. Seeds change the starting weights; resume is exact for a round-2 variant.
other = run('T-402', 'T', seed=402)
assert other['configuration']['seed'] == 402 and other['history'] != t['history']
paused = run('T-resumed', 'T', ['--stop-after-batches', '1'])
assert paused['status'] == 'paused'
resumed = run('T-resumed', 'T', resume=True)
assert resumed['history'] == t['history'] and resumed['development_metrics'] == t['development_metrics']
checks.append('seed 402 differs from 401; paused and resumed run matches uninterrupted run')

# 6. Round-2 variants default to 40 epochs and patience 5; R keeps C1's 10 and 3; caps are enforced.
spec = importlib.util.spec_from_file_location('run_weather', RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
assert runner.ROUND2['R'] == {'context': 72, 'units': 32, 'learning_rate': .001, 'epochs': 10, 'patience': 3,
                              'time_features': False, 'change_target': False, 'layers': 1, 'dropout': 0.}
assert runner.ROUND2['L']['epochs'] == 40 and runner.ROUND2['L']['patience'] == 5
too_long = [sys.executable, '-B', str(RUNNER), '--protocol', str(PROTOCOL), '--output', str(OUT / 'too-long'),
            '--variant', 'L', '--epochs', '41', '--qa', '--sample-limit', '512']
assert subprocess.run(too_long, capture_output=True, timeout=20).returncode != 0
assert not (OUT / 'too-long').exists()
checks.append('epoch and patience settings per protocol; more than 40 epochs refused')

for result in [b0, t, d, s, tds, other, resumed]:
    assert result['official_test_scored'] is False and result['finite_results'] and result['weights_changed']

receipt = {'passed': True, 'output': str(OUT), 'checks': checks,
           'runner_sha256': hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
           'worker_sha256': hashlib.sha256(WORKER.read_bytes()).hexdigest()}
(OUT / 'e2e-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
