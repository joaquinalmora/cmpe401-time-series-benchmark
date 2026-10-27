"""End-to-end acceptance check; preserves a timestamped, reviewable output folder."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'outputs' / ('smoke-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
subprocess.run([sys.executable, str(ROOT / 'scripts/prepare_data.py'), '--check'], cwd=ROOT, check=True, timeout=120)
subprocess.run([sys.executable, str(ROOT / 'scripts/smoke.py'), '--output', str(output)], cwd=ROOT, check=True, timeout=600)
result = json.loads((output / 'result.json').read_text())
assert result['purpose'] == 'pipeline_feasibility_not_model_quality'
assert result['device'] == 'CPU' and result['cpu_threads'] == 2
assert result['official_test_scored'] is False
assert result['data_sha256']
assert set(result['models']) == {'forda_transformer', 'weather_lstm'}
for name, row in result['models'].items():
    assert row['epochs'] == 1 and row['train_examples'] == 8 and row['eval_examples'] == 4
    assert row['optimizer_steps'] == 4 and row['weights_changed'] is True
    assert row['finite_loss'] is True and row['finite_predictions'] is True
    assert row['reload_matches'] is True and row['train_eval_disjoint'] is True
    assert row['elapsed_seconds'] < 300
    assert (output / row['model_path']).is_file()
    assert (output / row['prediction_path']).is_file()
assert result['models']['forda_transformer']['input_shape'] == [500, 1]
assert result['models']['weather_lstm']['input_shape'] == [120, 7]
(output / 'e2e-receipt.json').write_text(json.dumps({'passed':True, 'models':list(result['models']), 'result':'result.json'},indent=2)+'\n')
print('E2E PASSED:', output)
