"""Verify the executable using a constructed ranking reversal with hand-calculated losses."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
QUARTERS = [
    ('2022Q1', '2022-04-28', '2022-06-29'), ('2022Q2', '2022-07-28', '2022-09-29'),
    ('2022Q3', '2022-10-27', '2022-12-22'), ('2022Q4', '2023-01-26', '2023-03-30'),
    ('2023Q1', '2023-04-27', '2023-06-29'), ('2023Q2', '2023-07-27', '2023-09-28'),
]


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (q, advance, third) in enumerate(QUARTERS):
        rows.extend([(q, 'advance', advance, 2, 'fixture://advance'),
                     (q, 'third', third, 4 * (i % 2), 'fixture://third')])

    def invoke(name, data, expect_success):
        archive = output / (name + '.csv')
        with archive.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['quarter', 'edition', 'published_on', 'growth_pct', 'source_url'])
            writer.writerows(data)
        report = output / (name + '.json')
        run = subprocess.run([sys.executable, '-B', str(PACKAGE / 'replay.py'), '--releases', str(archive),
                              '--start', '2022Q1', '--end', '2023Q2', '--output', str(report)],
                             text=True, capture_output=True, timeout=20)
        if not expect_success:
            assert run.returncode != 0 and not report.exists(), run.stdout
            return run.stderr
        assert run.returncode == 0, (run.stdout, run.stderr)
        return json.loads(report.read_text())

    reversal = invoke('reversal', rows, True)
    outer = reversal['decisions']
    assert len(outer) == 1 and outer[0]['issue'] == '2023-04-28' and outer[0]['target_quarter'] == '2023Q2'
    assert outer[0]['completed_origins'] == 3 and outer[0]['latest_training_label_date'] == '2023-04-27'
    assert outer[0]['as_of']['choice'] == 'persistence'
    assert outer[0]['revised']['choice'] == 'mean_two'
    assert float(outer[0]['as_of']['deployed_prediction']) == 2 and float(outer[0]['revised']['deployed_prediction']) == 3
    assert reversal['summary']['choice_changes'] == 1 and float(reversal['summary']['outer_mae']['revised']) == 1
    assert float(reversal['summary']['outer_mae']['as_of']) == 0
    ties = invoke('ties', [(q, e, d, 2, url) for q, e, d, _, url in rows], True)
    assert ties['summary']['choice_changes'] == 0
    assert all(ties['decisions'][0][m]['choice'] == 'persistence' for m in ('as_of', 'revised'))
    assert 'Missing' in invoke('missing', rows[1:], False)
    delayed = [r if r[:2] != ('2022Q1', 'third') else (*r[:2], '2022-08-01', *r[3:]) for r in rows]
    assert 'not available' in invoke('late_prior', delayed, False)
    receipt = dict(status='passed', checks=['known history-dependent choice reversal', 'same deployment inputs and target',
                                            'exact ties prefer persistence', 'missing edition refused',
                                            'unavailable previous third refused'])
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
