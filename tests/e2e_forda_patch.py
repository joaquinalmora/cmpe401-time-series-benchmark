"""E2E acceptance for the patch Transformer (PT) and its no-attention control (PM), on a tiny QA subset."""
import hashlib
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
RUNNER = ROOT/'scripts/run_forda_patch.py'
BUILDER = ROOT/'scripts/forda_patch_model.py'
OUT = ROOT/'outputs'/('forda-patch-e2e-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir()
checks = []


def run(name, arm, seed=401, extra=()):
    command = [sys.executable, '-B', str(RUNNER), 'run', '--arm', arm, '--seed', str(seed),
               '--output', str(OUT/name), '--qa', *extra]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    (OUT/(name + '.log')).write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads((OUT/name/'result.json').read_text())


pt = run('PT-401', 'PT')
pm = run('PM-401', 'PM')
other = run('PT-402', 'PT', seed=402)

import keras  # noqa: E402
sys.path.insert(0, str(ROOT/'scripts'))
import forda_patch_model  # noqa: E402,F401  registers the position layer
models = {name: keras.models.load_model(OUT/name/'selected.keras', compile=False) for name in ['PT-401', 'PM-401']}
kinds = {name: [layer.__class__.__name__ for layer in m.layers] for name, m in models.items()}
assert kinds['PT-401'].count('MultiHeadAttention') == 3 and 'MultiHeadAttention' not in kinds['PM-401']
for m in models.values():
    assert m.input_shape == (None, 500, 1) and m.output_shape == (None, 2)
    reshape = next(layer for layer in m.layers if layer.__class__.__name__ == 'Reshape')
    assert reshape.output.shape[1:] == (25, 20)
checks.append('25 patches of 20 readings; PT has three attention layers and PM none')

# Patches exchange information only through attention: in PM, a patch's own token after the
# encoder depends on that patch alone.
encoder = {name: keras.Model(m.input, m.get_layer('final_norm').output) for name, m in models.items()}
signal = np.random.default_rng(0).normal(size=(1, 500, 1)).astype('float32')
changed = signal.copy()
changed[0, 480:] += 3.  # alter only the last patch
for name, model in encoder.items():
    first_patch_shift = float(np.abs(model(changed, training=False).numpy()[0, 0]
                                     - model(signal, training=False).numpy()[0, 0]).max())
    if name == 'PM-401':
        assert first_patch_shift < 1e-6, first_patch_shift
    else:
        assert first_patch_shift > 1e-4, first_patch_shift
checks.append('changing the last patch moves the first patch token in PT but not in PM')

raw = np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv', delimiter='\t')
with np.load(ROOT/'outputs/protocol-20260926T181423583378Z/protocol-data.npz') as d:
    val_ids = d['forda_validation'][:16]
labels = (raw[val_ids, 0] == 1).astype('int32')
for result, name in [(pt, 'PT-401'), (pm, 'PM-401'), (other, 'PT-402')]:
    assert result['status'] == 'complete' and result['qa'] and result['official_test_scored'] is False
    history = result['history']
    best = min(history, key=lambda row: row['development_cross_entropy'])
    assert result['selected_epoch'] == best['epoch']
    with np.load(OUT/name/'development-predictions.npz') as p:
        np.testing.assert_array_equal(p['labels'], labels)
        probabilities = p['probabilities']
    assert abs(result['development_accuracy'] - float(np.mean(probabilities.argmax(1) == labels))) < 1e-12
    np.testing.assert_allclose(result['development_cross_entropy'], best['development_cross_entropy'], rtol=1e-5)
    reloaded = keras.models.load_model(OUT/name/'selected.keras', compile=False)
    x = raw[val_ids, 1:, None].astype('float32')
    np.testing.assert_allclose(reloaded(x, training=False).numpy(), probabilities, rtol=1e-5, atol=1e-6)
assert other['history'] != pt['history']
checks.append('selected epoch has the lowest development cross entropy; saved model reproduces its predictions; seeds differ')

again = subprocess.run([sys.executable, '-B', str(RUNNER), 'run', '--arm', 'PT', '--seed', '401',
                        '--output', str(OUT/'PT-401'), '--qa'], capture_output=True, timeout=60)
assert again.returncode != 0
checks.append('an existing run is never overwritten')

assert all('FordA_TEST' not in line for line in (OUT/'PT-401'/'opened-files.txt').read_text().splitlines())
assert any('FordA_TRAIN' in line for line in (OUT/'PT-401'/'opened-files.txt').read_text().splitlines())
checks.append('the worker opens FordA TRAIN and never FordA TEST')

receipt = {'passed': True, 'output': str(OUT), 'checks': checks,
           'runner_sha256': hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
           'builder_sha256': hashlib.sha256(BUILDER.read_bytes()).hexdigest()}
(OUT/'e2e-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
