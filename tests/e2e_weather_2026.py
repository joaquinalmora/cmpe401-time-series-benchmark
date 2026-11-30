"""E2E acceptance for the one-time 2026 weather test, on synthetic data relabelled from 2025.

No 2026 observation is read. QA seed runs stand in for the round-2 winner and R.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import assess_weather_2026 as assess  # noqa: E402

OUT = ROOT/'outputs'/('weather-2026-e2e-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir()
PROTOCOL = ROOT/'outputs/protocol-20260926T181423583378Z'
CSV_2025 = ROOT/'data/weather-transfer-2025-20261015/mpi_roof_2025.csv'
checks = []

# Synthetic "2026" archive: the first 30 days of 2025 relabelled, plus a duplicate row and one missing temperature.
lines = CSV_2025.read_bytes().decode('latin-1').splitlines()
body = [line.replace('.2025 ', '.2026 ', 1) for line in lines[1:30*144+1]]
body.insert(500, body[499])
# Original row 3000 is 2026-01-21 20:10, an hourly :10 row (index 3001 after the inserted duplicate).
fields = body[3001].split(',')
fields[2] = '-9999.00'
body[3001] = ','.join(fields)
synthetic = OUT/'mpi_roof.csv'
synthetic.write_bytes(('\n'.join([lines[0], *body]) + '\n').encode('latin-1'))

audit = assess.audit(synthetic, CSV_2025)
assert audit['header'] == assess.audit(CSV_2025, CSV_2025)['header']
assert audit['duplicate_timestamps'] == 1 and audit['sentinel_values'] >= 1
assert audit['non600second_steps'] == 0  # every step is ten minutes once the duplicate is dropped
assert audit['first_timestamp'] == '2026-01-01 00:10:00' and audit['last_timestamp'] == '2026-01-31 00:00:00'
assert audit['radiation_peak_hour_matches'] and audit['passed']
checks.append('audit counts duplicates and sentinels and checks the radiation clock against 2025')

with np.load(PROTOCOL/'protocol-data.npz') as d:
    mean, std = d['mean'], d['std']
data = assess.prepare(synthetic, mean, std)
times = data['target_time_ns']
assert str(np.datetime64(int(times[0]), 'ns')) == '2026-01-08T11:10:00.000000000'
assert np.all(np.diff(times) > 0) and np.all(times - data['time_ns'][data['anchors']] == 12*3600*10**9)
# 720 hourly rows give 541 anchors; the missing hour (index 500) removes the 168 whose input
# history contains it and the one whose target it is.
assert len(data['time_ns']) == 720 and len(times) == 541 - 169
missing = np.datetime64('2026-01-21T20:10', 'ns').astype('int64')
assert missing not in times and missing not in data['time_ns'][data['anchors']]
np.testing.assert_allclose(data['target_temperature'], data['weather_features'][data['anchors'] + 12, 1])
checks.append('targets start 2026-01-08 11:10, exactly 12 hours ahead, with gaps excluded')

# Stand-in round-2 runs: QA runs of D (change target) and R, three seeds each.
for name in ['D', 'R']:
    for seed in [401, 402, 403]:
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts/run_weather.py'), '--protocol', str(PROTOCOL),
                        '--output', str(OUT/'suite'/f'{name}-{seed}'), '--variant', name, '--seed', str(seed),
                        '--qa', '--sample-limit', '512', '--epochs', '1', '--seconds', '120', '--memory-mb', '2000'],
                       check=True, capture_output=True, timeout=150)
runs = []
for path in sorted((OUT/'suite').iterdir()):
    r = json.loads((path/'result.json').read_text())
    runs.append({'run': path.name, 'status': r['status'], 'checkpoint': str(path/r['selected_checkpoint']),
                 'checkpoint_sha256': r['selected_checkpoint_sha256']})
freeze = OUT/'suite'/'selection-freeze.json'
freeze.write_text(json.dumps({'winner': 'D', 'runs': runs, 'year_2026_downloaded': False}))

result = assess.assess(freeze, synthetic, audit, OUT/'claim.json', OUT/'assessment')
predictions = {k: np.load(OUT/'assessment'/f'predictions-{k}.npz')['prediction'] for k in result['methods']}
np.testing.assert_allclose(predictions['deployed'], np.mean([predictions[f'D-{s}'] for s in [401, 402, 403]], axis=0), atol=1e-9)
np.testing.assert_allclose(predictions['R_average'], np.mean([predictions[f'R-{s}'] for s in [401, 402, 403]], axis=0), atol=1e-9)
np.testing.assert_allclose(predictions['persistence'], data['weather_features'][data['anchors'], 1])
np.testing.assert_allclose(predictions['daily_seasonal'], data['weather_features'][data['anchors'] - 12, 1])
checks.append('deployed and R averages are the mean of their seed models; persistence and seasonal references')

# The change-target model's 2026 forecast is its output plus the last temperature, computed independently.
import keras  # noqa: E402
model = keras.models.load_model(OUT/'suite'/'D-401'/json.loads((OUT/'suite'/'D-401'/'result.json').read_text())['selected_checkpoint'], compile=False)
x = data['features'][data['anchors'][:, None] + np.arange(-71, 1)]
manual = (model(x, training=False).numpy()[:, 0] + data['features'][data['anchors'], 1]) * std[1] + mean[1]
np.testing.assert_allclose(predictions['D-401'], manual, atol=1e-4)
checks.append('change-target forecasts add the last temperature back')

# A time-input and change-target model (the K recipe) gets each input step's own clock columns.
subprocess.run([sys.executable, '-B', str(ROOT/'scripts/run_weather.py'), '--protocol', str(PROTOCOL),
                '--output', str(OUT/'TD'), '--variant', 'TD', '--qa', '--sample-limit', '512', '--epochs', '1',
                '--seconds', '120', '--memory-mb', '2000'], check=True, capture_output=True, timeout=150)
checkpoint = OUT/'TD'/json.loads((OUT/'TD'/'result.json').read_text())['selected_checkpoint']
model = keras.models.load_model(checkpoint, compile=False)
steps = data['anchors'][:, None] + np.arange(-71, 1)
clock = assess.time_features(data['time_ns'])
x = np.concatenate([data['features'][steps], clock[steps]], axis=2)
manual = (model(x, training=False).numpy()[:, 0] + data['features'][data['anchors'], 1]) * std[1] + mean[1]
np.testing.assert_allclose(assess.forecast(keras, checkpoint, data, mean, std), manual, atol=1e-4)
checks.append('time-input forecasts use each step\'s own hour and day-of-year columns')

metrics = result['metrics']
truth = data['target_temperature']
for name, values in predictions.items():
    assert abs(metrics[name]['mae_celsius'] - float(np.mean(np.abs(values - truth)))) < 1e-9
primary = result['comparisons']['deployed_minus_C1']
assert abs(primary['paired_mean'] - (metrics['deployed']['mae_celsius'] - metrics['C1']['mae_celsius'])) < 1e-9
assert set(result['comparisons']) == {'deployed_minus_C1', 'R_average_minus_C1', 'deployed_minus_R_average', 'deployed_minus_ridge'}
assert primary['replicates'] == 2000 and primary['seed'] == 419 and primary['calendar_block_days'] == 14
assert result['practical_margin_celsius'] == .05
checks.append('MAE recomputed for every method; four predeclared paired comparisons with the 2025 bootstrap')

try:
    assess.assess(freeze, synthetic, audit, OUT/'claim.json', OUT/'assessment-again')
except FileExistsError:
    pass
else:
    raise AssertionError('A second assessment was allowed')
checks.append('one-time claim refuses a second assessment')

refused = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/assess_weather_2026.py'), 'download',
                          '--suite', str(OUT/'no-freeze')], capture_output=True, timeout=30)
assert refused.returncode != 0 and not (OUT/'no-freeze').exists()
checks.append('download refused before a selection freeze exists')

receipt = {'passed': True, 'output': str(OUT), 'checks': checks,
           'script_sha256': hashlib.sha256((ROOT/'scripts/assess_weather_2026.py').read_bytes()).hexdigest()}
(OUT/'e2e-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
