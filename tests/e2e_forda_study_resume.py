"""Real-process FordA interruption/resume must match uninterrupted training."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_forda_study.py'
assert RUNNER.is_file(), 'Missing resumable FordA training runner'
ROOT_OUT = ROOT / 'outputs' / ('forda-study-resume-qa-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
ROOT_OUT.mkdir()

arm = sys.argv[1] if len(sys.argv)>1 else 'AP'
assert arm in ('M','P','A','AP')
def run(name, *extra, expected=0):
    out = ROOT_OUT / name
    cmd = [sys.executable, '-B', str(RUNNER), '--output', str(out), '--qa',
           '--arm', arm, '--epochs', '2', '--seconds', '180' if '--resume' in extra else '150', *extra]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=200)
    assert result.returncode == expected, result.stdout + result.stderr
    return out

full = run('full')
paused = run('resumed', '--stop-after-steps', '1')
state = json.loads((paused/'state.json').read_text())
assert state['optimizer_steps'] == 1 and state['offset'] == 8
resumed = run('resumed', '--resume')
a = json.loads((full/'state.json').read_text())
b = json.loads((resumed/'state.json').read_text())
assert a['epoch'] == b['epoch'] == 2
assert a['optimizer_steps'] == b['optimizer_steps'] == 6
for left_row, right_row in zip(a['history'], b['history'], strict=True):
    assert left_row.keys() == right_row.keys()
    np.testing.assert_allclose(list(left_row.values()), list(right_row.values()), rtol=1e-5, atol=1e-6)
np.testing.assert_allclose(a['best_loss'], b['best_loss'], rtol=1e-5, atol=1e-6)
assert a['best_epoch'] == b['best_epoch']
assert a['wait'] == b['wait'] and a['status'] == b['status'] == 'complete'
for name in ('full', 'resumed'):
    report = json.loads((ROOT_OUT/name/'result.json').read_text())
    assert report['official_test_scored'] is False and report['qa']
    assert report['development_count'] == 16
    assert report['checkpoint_restoration_verified']
    assert report['resume_restoration_verified'] == (name == 'resumed')
left = np.load(full / a['variables_file'])
right = np.load(resumed / b['variables_file'])
assert left.files == right.files
for key in left.files:
    if left[key].dtype.kind in 'iu':
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)
    else:
        np.testing.assert_allclose(left[key], right[key], rtol=1e-5, atol=1e-6, err_msg=key)
left = np.load(full/'development-predictions.npz')
right = np.load(resumed/'development-predictions.npz')
for key in left.files:
    if left[key].dtype.kind in 'iu':
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)
    else:
        np.testing.assert_allclose(left[key], right[key], rtol=1e-5, atol=1e-6, err_msg=key)
# Reject attempts to overwrite a run or silently change its training recipe.
run('full', expected=2)
run('resumed', '--resume', '--batch-size', '4', expected=2)
run('resumed', '--resume', expected=2)
# Stopping after the final training batch must resume validation without replaying updates.
end = run('epoch-boundary', '--stop-after-steps', '3')
assert json.loads((end/'state.json').read_text())['offset'] == 24
run('epoch-boundary', '--resume')
c = json.loads((end/'state.json').read_text())
assert c['optimizer_steps'] == 6
for left_row, right_row in zip(a['history'], c['history'], strict=True):
    np.testing.assert_allclose(list(left_row.values()), list(right_row.values()), rtol=1e-5, atol=1e-6)
receipt = {'passed': True, 'output': str(ROOT_OUT), 'runner': str(RUNNER), 'arm': arm,
    'float_tolerance': {'rtol': 1e-5, 'atol': 1e-6},
    'checks': ['new study '+arm+' and nonzero dropout', 'separate process stop/resume',
        'all structurally matched dropout generator states restored exactly', 'model and Adam variables agree within float32 tolerance',
        'epoch shuffling and mid-epoch cursor restored', 'best checkpoint and patience restored',
        'development predictions agree within float32 tolerance', 'epoch-boundary validation resumes without updates replay',
        'fresh outputs and immutable training recipe across different session windows', 'official TEST remains unscored']}
(ROOT_OUT/'e2e-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
