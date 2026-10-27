"""Relocated protocol installation processes; opaque synthetic bytes, no datasets/models.

Failures: absent or altered evidence, false QA receipt, metadata substitution,
symlink escape, replacing a historical target, and partial installation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = 'protocol-20260926T181423583378Z'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    project = output/'relocated project/time-series-benchmark'
    (project/'scripts').mkdir(parents=True)
    shutil.copyfile(ROOT/'scripts/install_protocol.py', project/'scripts/install_protocol.py')
    metadata = dict(protocol_version=1, seed=401, raw_data_modified=False, official_test_scored=False,
                    source_hashes={'synthetic': '1'*64}, forda={'train_count': 8, 'validation_count': 2})
    payload = b'Explicit synthetic opaque protocol bytes; never parsed as arrays.'
    expected = hashlib.sha256(payload).hexdigest()
    write(project/'reports/evaluation-protocol-receipt.json', dict(passed=True, derivative_sha256=expected))
    write(project/'reports/evaluation-protocol-data.json', metadata)
    source = project/'outputs/generated protocol'
    source.mkdir(parents=True)
    (source/'protocol-data.npz').write_bytes(payload)
    write(source/'protocol.json', metadata)
    write(source/'e2e-receipt.json', dict(passed=True, derivative_sha256=expected))
    env = os.environ|{'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}

    def invoke(name, success=True, *extra):
        command = [sys.executable, '-I', '-B', str(project/'scripts/install_protocol.py'),
                   '--source', str(source), '--output', str(project/'outputs'/name), *extra]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
        (output/(name+'.log')).write_text(result.stdout+result.stderr)
        assert (result.returncode == 0) == success, result.stdout+result.stderr
        return project/'outputs'/name

    checked = invoke('check', True, '--check-only')
    target = project/'outputs'/CANONICAL
    assert not target.exists()
    assert json.loads((checked/'receipt.json').read_text())['installed'] is False
    installed = invoke('install')
    assert json.loads((installed/'receipt.json').read_text())['installed'] is True
    original = {p.name: p.read_bytes() for p in target.iterdir()}
    assert (target/'protocol-data.npz').read_bytes() == payload
    invoke('overwrite', False)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == original
    shutil.rmtree(target)  # Test-owned synthetic target only.
    (source/'protocol-data.npz').write_bytes(payload+b'changed')
    invoke('changed-payload', False); assert not target.exists()
    (source/'protocol-data.npz').write_bytes(payload)
    write(source/'protocol.json', metadata|{'seed': 999})
    invoke('changed-metadata', False); assert not target.exists()
    write(source/'protocol.json', metadata)
    write(source/'e2e-receipt.json', dict(passed=False, derivative_sha256=expected))
    invoke('failed-qa', False); assert not target.exists()
    write(source/'e2e-receipt.json', dict(passed=True, derivative_sha256=expected))
    (source/'protocol-data.npz').unlink()
    (source/'protocol-data.npz').symlink_to(output/'outside.npz')
    (output/'outside.npz').write_bytes(payload)
    invoke('symlink', False); assert not target.exists()
    receipt = dict(status='passed', synthetic=True, models_loaded=0, real_data_access=False,
                   checks=['Relocated check-only and canonical install preserve exact verified bytes',
                           'Existing target refuses without changing any file',
                           'Changed payload/metadata, failed QA and symlink inputs refuse before installation'],
                   source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [ROOT/'scripts/install_protocol.py', Path(__file__).resolve()]})
    write(output/'receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2))
