"""E2E acceptance: bounded actual training, exact resume, retained artifacts."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / ('weather-e2e-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
OUT.mkdir()
PROTOCOL = ROOT / 'outputs/protocol-20260926T181423583378Z'
RUNNER = ROOT / 'scripts/run_weather.py'
assert RUNNER.is_file(), 'Missing bounded weather runner'

def run(name, extra=(), resume=False, seconds=90):
    output = OUT / name
    command = [sys.executable, '-B', str(RUNNER), '--protocol', str(PROTOCOL),
               '--output', str(output), '--variant', 'B0', '--seconds', str(seconds),
               '--memory-mb', '1500', '--sample-limit', '512', '--epochs', '2', '--qa']
    if resume:
        command += ['--resume']
    command += list(extra)
    result = subprocess.run(command, timeout=110, capture_output=True, text=True)
    (OUT / (name + ('-resume' if resume else '') + '.log')).write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads((output / 'result.json').read_text())

partial = run('resumed', ['--stop-after-batches', '1'])
assert partial['status'] == 'paused' and partial['optimizer_steps'] == 1
assert partial['official_test_scored'] is False
resumed = run('resumed', resume=True)
whole = run('whole')
assert resumed['status'] == whole['status'] == 'complete'
assert resumed['optimizer_steps'] == whole['optimizer_steps'] == 4
assert resumed['history'] == whole['history'], 'Resumed trajectory changed'
assert resumed['development_metrics'] == whole['development_metrics']
assert resumed['target_ids_sha256'] == whole['target_ids_sha256']
assert resumed['qa'] and whole['qa']
assert resumed['reload_predictions_match']
assert resumed['weights_changed'] and resumed['finite_results']
assert resumed['checkpoint_optimizer_steps'] == 4
assert resumed['selected_epoch'] == min(resumed['history'], key=lambda h: h['development_mse'])['epoch']
assert resumed['persistence_metrics']['mae_celsius'] > 0
assert resumed['wall_seconds'] <= 90
assert resumed['peak_tree_rss_bytes'] <= 1500 * 10**6

# The same output cannot be overwritten and incompatible resume is rejected.
command = [sys.executable, '-B', str(RUNNER), '--protocol', str(PROTOCOL), '--output',
           str(OUT / 'whole'), '--variant', 'B0', '--seconds', '90']
assert subprocess.run(command, capture_output=True, timeout=10).returncode != 0
command += ['--resume', '--variant', 'C2']
assert subprocess.run(command, capture_output=True, timeout=10).returncode != 0

# Exercise the real independent supervisor against stalled/oversized processes.
spec = importlib.util.spec_from_file_location('run_weather', RUNNER)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for kind, code, seconds, memory in [
    ('timeout', 'import time; time.sleep(30)', .5, 500),
    ('memory', 'import time; x=bytearray(120_000_000); time.sleep(30)', 5, 60),
]:
    folder = OUT / kind
    folder.mkdir()
    control = module.supervise([sys.executable, '-c', code], folder, seconds, memory, grace_seconds=.5)
    assert control['termination_reason'] == kind
    assert control['status'] == 'incomplete'
    assert control['wall_seconds'] < 7

# Hash/protocol tampering fails before training without changing source inputs.
bad = OUT / 'bad-protocol'
bad.mkdir()
for filename in ['protocol.json', 'e2e-receipt.json']:
    (bad / filename).write_bytes((PROTOCOL / filename).read_bytes())
(bad / 'protocol-data.npz').write_bytes(b'bad')
cmd = [sys.executable, '-B', str(RUNNER), '--protocol', str(bad), '--output', str(OUT / 'bad-run'),
       '--variant', 'B0', '--seconds', '20', '--qa', '--sample-limit', '512', '--epochs', '2']
assert subprocess.run(cmd, capture_output=True, timeout=25).returncode != 0

receipt = {'passed': True, 'output': str(OUT), 'checks': [
    'actual training weight updates', 'batch checkpoint with optimizer state',
    'resume identical to uninterrupted training', 'best development checkpoint',
    'finite loss and original-unit metrics', 'reload predictions match',
    'timeout supervisor', 'memory supervisor', 'no output overwrite',
    'incompatible resume rejected', 'tampered data rejected', 'final test not scored'],
    'runner_sha256': hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
    'worker_sha256': hashlib.sha256((ROOT/'scripts/weather_worker.py').read_bytes()).hexdigest()}
(OUT / 'e2e-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
