"""Exercise the forecast-audit CLI end to end on a synthetic vintage archive.

Failure cases include leaked future values, unpublished revisions, false positives
on announced schedules, nondeterminism, vacuous passes and overwritten reports.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]
EXAMPLE = PACKAGE / 'examples' / 'forecast'


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    controls = out / 'controls.py'
    controls.write_text("""
def unstable(rows, origin, horizon):
    import secrets
    return secrets.randbits(50)

def missing(rows, origin, horizon):
    return [r['value'] for r in rows if r['series'] == 'backlog'][0]
""")
    env = dict(os.environ, PYTHONPATH=str(PACKAGE / 'src'), PYTHONDONTWRITEBYTECODE='1')
    checks = []

    def invoke(name, expected, pipeline=None, adapter=EXAMPLE / 'adapters.py', origins=('2', '3', '4')):
        report = out / (name + '.json')
        command = [sys.executable, '-B', '-m', 'sealedbench', 'audit-forecast',
                   '--series', str(EXAMPLE / 'observations.csv'), '--pipeline', f'{adapter}:{pipeline or name}',
                   '--origins', *origins, '--horizon', '1', '--unit', 'hour', '--output', str(report)]
        proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)
        assert proc.returncode == expected, (name, proc.stdout, proc.stderr)
        return json.loads(report.read_text())

    clean = invoke('scheduled_promo', 0)
    assert clean['status'] == 'no_change_detected' and clean['origins'][0]['available_rows'] == 4
    assert clean['origins'][1]['as_of'] == 7
    checks.append('advance-known future covariate retained at actual forecast target')

    leak = invoke('full_mean', 1)
    assert leak['status'] == 'changed' and leak['first_affected_origin'] == 2
    assert leak['origins'][0]['as_of'] == 12 and leak['origins'][0]['target_time'] == 3
    checks.append('full-sample mean uses unavailable observations')

    first = invoke('latest_revision', 1)['origins'][0]
    assert first['as_of'] == 12 and first['full'] == 99
    assert first['changed_interventions'] == ['as_of', 'late_revision']
    checks.append('isolated late-revision dependency with archived and available forecasts')

    assert invoke('causal_mean', 0)['status'] == 'no_change_detected'
    assert 'future_observation' in invoke('centered', 1)['origins'][0]['changed_interventions']
    delayed = invoke('backlog', 1)
    assert delayed['origins'][0]['changed_interventions'] == ['as_of', 'late_release']
    assert delayed['origins'][-1]['status'] == 'no_change_detected'
    checks.extend(['causal history passes', 'centered window flagged', 'late release stops triggering on publication'])

    assert invoke('unstable', 2, adapter=controls)['status'] == 'inconclusive'
    assert invoke('missing', 2, adapter=controls)['origins'][0]['status'] == 'inconclusive'
    checks.extend(['unstable pipeline inconclusive', 'unavailable required input inconclusive'])

    prior = (out / 'scheduled_promo.json').read_bytes()
    invoke('scheduled_promo', 2)
    assert prior == (out / 'scheduled_promo.json').read_bytes()
    checks.append('previous report preserved')
    assert invoke('fully_released', 2, pipeline='causal_mean', origins=('5',))['status'] == 'inconclusive'
    checks.append('all information released at origin yields insufficient evidence')
    receipt = dict(status='passed', synthetic=True, checks=checks)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output.resolve())
