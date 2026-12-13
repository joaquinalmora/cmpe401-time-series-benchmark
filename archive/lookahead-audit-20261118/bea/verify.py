"""Check the installed CLI exit status and the predeclared BEA vintage comparisons."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def run(cli, output):
    result = subprocess.run([cli, 'audit-forecast', '--series', str(HERE / 'gdp.csv'),
                             '--pipeline', str(HERE / 'persistence.py') + ':forecast',
                             '--origins', '26', '89', '--horizon', '1', '--unit', 'day',
                             '--output', str(output)], capture_output=True, text=True, check=False)
    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    report = json.loads(output.read_text())
    first, second = report['origins']
    assert report['status'] == 'changed' and report['first_affected_origin'] == 26
    assert report['horizon'] == 1 and report['unit'] == 'day'
    assert (first['origin'], first['target_time'], first['as_of'], first['full']) == (26, 27, 1.6, 1.4)
    assert (first['available_rows'], first['hidden_by_kind']['late_revision']) == (1, 2)
    assert first['changed_interventions'] == ['as_of', 'late_revision']
    assert (second['origin'], second['target_time'], second['as_of'], second['full']) == (89, 90, 1.4, 1.4)
    assert second['status'] == 'unexercised' and second['unavailable_rows'] == 0
    print('Verified dates, forecasts and release-dependent outcomes for both origins.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', default='sealedbench')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.cli, args.output)
