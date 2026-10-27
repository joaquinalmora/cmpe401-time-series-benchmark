"""Process-level proof that sealedbench keeps TEST sealed until one recorded final.

Written before the implementation. Ways the harness could fail:
- a candidate reads TEST during development: directly, via a symlink or via a
  hard link, or contacts the network, and the run still produces a selection;
- the development split is not deterministic, not stratified, overlaps, or
  lets an exact duplicate series cross train/development;
- selection ignores the declared rule or tie order, or freeze accepts an edited
  development record;
- final runs after the data, candidate source or freeze changed;
- TEST is scored twice: by repeating final, by a new output directory, after a
  crash, or for a set that was closed before the harness existed;
- the ledger claim is written after TEST is read, so a crash leaves no record;
- Wilson interval or exact McNemar arithmetic is wrong;
- outputs overwrite earlier evidence or inputs are mutated.
Synthetic data only; no project dataset is opened.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    checks = []

    def invoke(name, *args, success=True):
        env = {'PATH': os.environ['PATH'], 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(PACKAGE / 'src'),
               'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'VECLIB_MAXIMUM_THREADS': '2',
               'TOY_TEST': str(output / 'data/Toy_TEST.tsv')}
        proc = subprocess.run([sys.executable, '-B', '-m', 'sealedbench', *map(str, args)], capture_output=True,
                              text=True, timeout=300, env=env, cwd=output)
        (output / (name + '.log')).write_text(proc.stdout + proc.stderr)
        assert (proc.returncode == 0) == success, name + '\n' + proc.stdout + proc.stderr
        return proc

    def load(path):
        return json.loads(Path(path).read_text())

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    rng = random.Random(401)

    def series(label):
        phase = rng.random() * 6.28
        return [round(math.sin(i / 4 + phase) * (1 if label == 1 else .3) + rng.gauss(0, .4), 6) for i in range(40)]

    data = output / 'data'
    data.mkdir()
    train_rows = [[label] + series(label) for label in [1] * 30 + [2] * 50]
    train_rows.append(list(train_rows[0]))  # exact duplicate pair must stay on one side of the split
    for name, rows in [('Toy_TRAIN.tsv', train_rows),
                       ('Toy_TEST.tsv', [[label] + series(label) for label in [1] * 20 + [2] * 20])]:
        (data / name).write_text('\n'.join('\t'.join(map(str, r)) for r in rows) + '\n')
    inputs = {p.name: digest(p) for p in data.iterdir()}

    invoke('register', 'register', '--name', 'Toy', '--train', data / 'Toy_TRAIN.tsv', '--test', data / 'Toy_TEST.tsv',
           '--output', 'toy.json')
    dataset = load(output / 'toy.json')
    assert dataset['test']['sha256'] == inputs['Toy_TEST.tsv'] and dataset['train']['count'] == 81
    assert 'labels' not in json.dumps(dataset['test']), 'registration records TEST identity only'
    checks.append('registration binds TRAIN/TEST bytes; TEST is hashed, never parsed')

    plugin = output / 'plugins.py'
    plugin.write_text('''
import os, socket
from pathlib import Path
TEST = os.environ.get('TOY_TEST')
class Peek:
    def __init__(self, route='direct'): self.route = route
    def fit(self, x, y):
        path = Path(TEST)
        if self.route == 'symlink':
            link = Path('peek-link.tsv'); link.symlink_to(path); path = link
        if self.route == 'hardlink':
            link = Path('peek-hard.tsv'); os.link(path, link); path = link
        if self.route == 'network':
            socket.create_connection(('127.0.0.1', 9), timeout=1)
        path.read_text()
        return self
    def predict(self, x): return [0] * len(x)
class Crash:
    def fit(self, x, y): raise RuntimeError('synthetic fit crash')
    def predict(self, x): return [0] * len(x)
class CrashOnFull:
    def fit(self, x, y):
        if len(x) > 70: raise RuntimeError('synthetic crash on the full TRAIN refit')
        return self
    def predict(self, x): return [1] * len(x)
''')
    candidates = dict(selection='accuracy', final_fit='full_train', split_seed=431, candidates=[
        dict(name='majority', model='builtin:majority', params={}),
        dict(name='1nn-znorm', model='builtin:nearest_neighbor', params=dict(znormalize=True)),
        dict(name='ridge', model='builtin:ridge', params=dict(alpha=1.0)),
        dict(name='1nn-copy', model='builtin:nearest_neighbor', params=dict(znormalize=True))])
    (output / 'candidates.json').write_text(json.dumps(candidates))
    invoke('develop', 'develop', '--dataset', 'toy.json', '--candidates', 'candidates.json', '--output', 'dev')
    dev = load(output / 'dev/development.json')
    split = dev['split']
    assert split['train'] + split['development'] == 81 and split['development'] == math.ceil(81 * .2)
    assert split['development_class_counts'] == {'1': 7, '2': 10}, split
    assert split['duplicate_groups_kept_together'] == 1
    results = {r['name']: r for r in dev['results']}
    assert results['majority']['accuracy'] == 10 / 17
    assert results['1nn-znorm']['accuracy'] == results['1nn-copy']['accuracy']
    assert all(r['fit_seconds'] >= 0 and r['peak_rss_bytes'] > 0 for r in dev['results'])
    invoke('develop-repeat', 'develop', '--dataset', 'toy.json', '--candidates', 'candidates.json', '--output', 'dev2')
    again = load(output / 'dev2/development.json')
    assert again['split'] == dev['split'] and [r['accuracy'] for r in again['results']] == [r['accuracy'] for r in dev['results']]
    checks.append('deterministic stratified TRAIN-only split keeps duplicates together; candidates scored with cost')

    for route in ['direct', 'symlink', 'hardlink', 'network']:
        bad = dict(candidates, candidates=[dict(name='peek', model='file:plugins.py:Peek', params=dict(route=route))])
        (output / ('peek-%s.json' % route)).write_text(json.dumps(bad))
        proc = invoke('deny-peek-' + route, 'develop', '--dataset', 'toy.json', '--candidates', 'peek-%s.json' % route,
                      '--output', 'peek-' + route, success=False)
        assert 'sealed' in proc.stderr.lower(), proc.stderr
        assert not (output / ('peek-' + route) / 'development.json').exists()
    checks.append('development refuses TEST access directly, by symlink and by hard link, and refuses network use')

    invoke('freeze', 'freeze', '--development', 'dev', '--output', 'freeze')
    frozen = load(output / 'freeze/freeze.json')
    best = max(r['accuracy'] for r in dev['results'])
    first_best = next(r['name'] for r in dev['results'] if r['accuracy'] == best)
    assert frozen['selected']['name'] == first_best and first_best != '1nn-copy', 'ties resolve to declared order'
    edited = load(output / 'dev2/development.json')
    edited['results'][0]['accuracy'] = 1.0
    (output / 'dev2/development.json').write_text(json.dumps(edited))
    invoke('deny-freeze-edited', 'freeze', '--development', 'dev2', '--output', 'freeze-edited', success=False)
    checks.append('freeze applies the declared rule and tie order and refuses an edited development record')

    ledger = output / 'ledger'
    original_train = (data / 'Toy_TRAIN.tsv').read_bytes()
    (data / 'Toy_TRAIN.tsv').write_bytes(original_train + b'1\t' + b'\t'.join([b'0'] * 40) + b'\n')
    invoke('deny-final-train-changed', 'final', '--freeze', 'freeze', '--ledger', ledger, '--output', 'final-x', success=False)
    (data / 'Toy_TRAIN.tsv').write_bytes(original_train)
    assert not ledger.exists() or not any(ledger.iterdir()), 'refusal before verification must not claim TEST'
    invoke('final', 'final', '--freeze', 'freeze', '--ledger', ledger, '--output', 'final')
    final = load(output / 'final/final.json')
    n, k = 40, final['correct']
    p, z = k / n, 1.959963984540054
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert abs(final['wilson_95'][0] - (centre - half)) < 1e-12 and abs(final['wilson_95'][1] - (centre + half)) < 1e-12
    assert final['test_sha256'] == inputs['Toy_TEST.tsv'] and len(load(output / 'final/predictions.json')) == 40
    claim = load(ledger / (inputs['Toy_TEST.tsv'] + '.json'))
    assert claim['status'] == 'scored' and claim['freeze_sha256'] == digest(output / 'freeze/freeze.json')
    invoke('deny-final-repeat', 'final', '--freeze', 'freeze', '--ledger', ledger, '--output', 'final-again', success=False)
    checks.append('one final per TEST set: verified before claiming, Wilson interval exact, repeat refused')

    crash = dict(candidates, candidates=[dict(name='crash', model='file:plugins.py:Crash', params={})])
    (output / 'crash.json').write_text(json.dumps(crash))
    invoke('develop-crash', 'develop', '--dataset', 'toy.json', '--candidates', 'crash.json', '--output', 'dev-crash')
    assert load(output / 'dev-crash/development.json')['results'][0]['status'] == 'failed'
    invoke('deny-freeze-all-failed', 'freeze', '--development', 'dev-crash', '--output', 'freeze-crash', success=False)
    checks.append('a candidate that fails in development is recorded and cannot be selected')

    def second_dataset(name, extra_rows):
        test = data / (name + '_TEST.tsv')
        test.write_text((data / 'Toy_TEST.tsv').read_text() + ''.join(
            '1\t' + '\t'.join([str(v)] * 40) + '\n' for v in range(extra_rows)))
        invoke('register-' + name, 'register', '--name', name, '--train', data / 'Toy_TRAIN.tsv', '--test', test,
               '--output', name + '.json')
        return test

    late = second_dataset('Late', 1)
    late_candidates = dict(candidates, candidates=[dict(name='late-crash', model='file:plugins.py:CrashOnFull', params={})])
    (output / 'late-candidates.json').write_text(json.dumps(late_candidates))
    invoke('develop-late', 'develop', '--dataset', 'Late.json', '--candidates', 'late-candidates.json', '--output', 'dev-late')
    invoke('freeze-late', 'freeze', '--development', 'dev-late', '--output', 'freeze-late')
    invoke('deny-final-crash', 'final', '--freeze', 'freeze-late', '--ledger', ledger, '--output', 'final-late', success=False)
    claim = load(ledger / (digest(late) + '.json'))
    assert claim['status'] == 'claimed', 'the claim precedes TEST access and survives a crash'
    invoke('deny-final-after-crash', 'final', '--freeze', 'freeze-late', '--ledger', ledger, '--output', 'final-late2', success=False)
    checks.append('a crash during final still consumes the TEST claim; retry refused')

    old = second_dataset('Old', 2)
    invoke('develop-old', 'develop', '--dataset', 'Old.json', '--candidates', 'candidates.json', '--output', 'dev-old')
    invoke('freeze-old', 'freeze', '--development', 'dev-old', '--output', 'freeze-old')
    invoke('close', 'close', '--ledger', ledger, '--test', old, '--reason', 'scored before the harness existed')
    proc = invoke('deny-final-closed', 'final', '--freeze', 'freeze-old', '--ledger', ledger, '--output', 'final-old', success=False)
    assert 'closed' in proc.stderr.lower(), proc.stderr
    invoke('deny-close-twice', 'close', '--ledger', ledger, '--test', old, '--reason', 'again', success=False)
    checks.append('historical closures registered with close are enforced like harness finals')

    mcnemar = output / 'mcnemar'
    mcnemar.mkdir()
    truth = [1] * 20 + [0] * 20
    a = truth[:]
    b = truth[:]
    for i in range(6):
        b[i] = 1 - b[i]          # a right, b wrong: 6
    for i in range(30, 32):
        a[i] = 1 - a[i]          # a wrong, b right: 2
    for name, preds in [('a', a), ('b', b)]:
        (mcnemar / name).mkdir()
        (mcnemar / name / 'final.json').write_text(json.dumps(dict(test_sha256='f' * 64, dataset='Toy')))
        (mcnemar / name / 'predictions.json').write_text(json.dumps([dict(index=i, label=t, prediction=p) for i, (t, p) in enumerate(zip(truth, preds))]))
    proc = invoke('compare', 'compare', '--a', mcnemar / 'a', '--b', mcnemar / 'b')
    result = json.loads(proc.stdout)
    exact = min(1.0, 2 * sum(math.comb(8, i) for i in range(0, 3)) / 2 ** 8)
    assert result['a_only_correct'] == 6 and result['b_only_correct'] == 2 and abs(result['exact_mcnemar_p'] - exact) < 1e-15
    checks.append('paired exact McNemar test matches the binomial computation')

    assert {p.name: digest(p) for p in data.iterdir() if p.name in inputs} == inputs
    invoke('deny-overwrite', 'develop', '--dataset', 'toy.json', '--candidates', 'candidates.json', '--output', 'dev', success=False)
    checks.append('inputs unchanged; existing outputs are never overwritten')

    receipt = dict(status='passed', checks=checks, synthetic_data=True, python=sys.version.split()[0],
                   command=[sys.executable, '-B', str(Path(__file__).resolve()), '--output', str(output)])
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2))
