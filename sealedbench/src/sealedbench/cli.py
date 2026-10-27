"""sealedbench: register -> develop -> freeze -> final (once per TEST set) -> compare.

Every command writes a fresh output directory and verifies the identities its
predecessor recorded. The ledger holds one claim file per TEST hash; a claim is
created before TEST is read and is never removed.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from . import __version__
from .core import (classification_metrics, development_split, exact_mcnemar, file_sha256, json_sha256, load_ucr,
                   wilson_95)
from .models import source_path
from .worker import VIOLATION_EXIT

SELECTIONS = ['accuracy', 'balanced_accuracy']
FINAL_FITS = ['train_split', 'full_train']


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exclusive=True):
    path = Path(path)
    if exclusive:
        with path.open('x') as stream:
            stream.write(json.dumps(value, indent=1) + '\n')
    else:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=1) + '\n')
        temporary.replace(path)
    return file_sha256(path)


def fresh(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def verify_dataset(dataset):
    for part in ['train', 'test']:
        if file_sha256(dataset[part]['path']) != dataset[part]['sha256']:
            raise SystemExit('%s file differs from its registered identity: %s' % (part.upper(), dataset[part]['path']))


def run_worker(job):
    bootstrap = ('import sys; sys.path.insert(0, %r); import runpy; '
                 'runpy.run_module("sealedbench.worker", run_name="__main__")') % str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)  # -I already ignores PYTHON* variables
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
        env.setdefault(key, '2')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return subprocess.run([sys.executable, '-I', '-B', '-c', bootstrap], input=json.dumps(job), capture_output=True,
                          text=True, env=env)


def register(args):
    labels, x = load_ucr(args.train)
    dataset = dict(name=args.name, format='ucr-text', registered=now(),
                   train=dict(path=str(Path(args.train).resolve()), sha256=file_sha256(args.train), count=len(labels),
                              length=x.shape[1], classes=sorted(set(labels), key=lambda c: (float(c), c))),
                   test=dict(path=str(Path(args.test).resolve()), sha256=file_sha256(args.test)))
    write(args.output, dataset)
    print(json.dumps(dict(status='registered', name=args.name, test_sha256=dataset['test']['sha256'])))


def develop(args):
    dataset, spec = read(args.dataset), read(args.candidates)
    base = Path(args.candidates).resolve().parent
    if spec['selection'] not in SELECTIONS or spec['final_fit'] not in FINAL_FITS:
        raise SystemExit('selection must be one of %s and final_fit one of %s' % (SELECTIONS, FINAL_FITS))
    names = [c['name'] for c in spec['candidates']]
    if len(set(names)) != len(names):
        raise SystemExit('Candidate names must be unique')
    verify_dataset(dataset)
    output = fresh(args.output)
    labels, x = load_ucr(dataset['train']['path'])
    _, _, _, _, split = development_split(labels, x, spec['split_seed'])
    results = []
    for candidate in spec['candidates']:
        source = source_path(candidate['model'], base)
        proc = run_worker(dict(mode='development', train_path=dataset['train']['path'],
                               test_path=dataset['test']['path'], split_seed=spec['split_seed'], fit_rows='train_split',
                               model=candidate['model'], params=candidate['params'], base=str(base)))
        (output / (candidate['name'] + '.log')).write_text(proc.stderr)
        if proc.returncode == VIOLATION_EXIT:
            sys.stderr.write('Sealed TEST violation by candidate %s; development aborted.\n%s' % (candidate['name'], proc.stderr))
            raise SystemExit(VIOLATION_EXIT)
        entry = dict(name=candidate['name'], model=candidate['model'], params=candidate['params'],
                     source_sha256=file_sha256(source))
        if proc.returncode:
            results.append(entry | dict(status='failed', error=(proc.stderr.strip().splitlines() or ['no output'])[-1]))
            continue
        run = json.loads(proc.stdout)
        metrics = classification_metrics(run['truth'], run['predicted'], run['classes'])
        results.append(entry | dict(status='complete', fit_seconds=run['fit_seconds'],
                                    predict_seconds=run['predict_seconds'], peak_rss_bytes=run['peak_rss_bytes']) | metrics)
    record = dict(tool='sealedbench', version=__version__, created=now(), dataset=dataset,
                  dataset_sha256=json_sha256(dataset), candidates=spec, candidate_base=str(base), split=split,
                  results=results)
    digest = write(output / 'development.json', record)
    write(output / 'receipt.json', dict(development_sha256=digest))
    print(json.dumps(dict(status='developed', output=str(output),
                          complete=sum(r['status'] == 'complete' for r in results), failed=sum(r['status'] == 'failed' for r in results))))


def freeze(args):
    directory = Path(args.development)
    # Detects edits that do not also rewrite the receipt; it is not a signature.
    if file_sha256(directory / 'development.json') != read(directory / 'receipt.json')['development_sha256']:
        raise SystemExit('Development record differs from its receipt')
    record = read(directory / 'development.json')
    rule = record['candidates']['selection']
    complete = [r for r in record['results'] if r['status'] == 'complete']
    if not complete:
        raise SystemExit('No candidate completed development; nothing can be frozen')
    best = max(r[rule] for r in complete)
    selected = next(r for r in complete if r[rule] == best)  # declared order breaks ties
    output = fresh(args.output)
    value = dict(tool='sealedbench', version=__version__, created=now(), selection_rule=rule,
                 final_fit=record['candidates']['final_fit'], split_seed=record['candidates']['split_seed'],
                 candidate_base=record['candidate_base'], dataset=record['dataset'],
                 development_sha256=file_sha256(directory / 'development.json'),
                 selected={k: selected[k] for k in ['name', 'model', 'params', 'source_sha256', rule]})
    write(output / 'freeze.json', value)
    print(json.dumps(dict(status='frozen', selected=selected['name'], **{rule: best})))


def claim_path(ledger, test_sha):
    return Path(ledger) / (test_sha + '.json')


def create_claim(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        existing = read(path)
        raise SystemExit('TEST set already %s (%s); one final per TEST set' % (
            existing['status'], existing.get('reason') or existing.get('created')))
    with os.fdopen(descriptor, 'w') as stream:
        stream.write(json.dumps(value, indent=1) + '\n')


def final(args):
    directory = Path(args.freeze)
    frozen = read(directory / 'freeze.json')
    dataset, selected = frozen['dataset'], frozen['selected']
    verify_dataset(dataset)
    base = frozen['candidate_base']
    source = source_path(selected['model'], base)
    if file_sha256(source) != selected['source_sha256']:
        raise SystemExit('Candidate source changed after freeze: ' + str(source))
    freeze_sha = file_sha256(directory / 'freeze.json')
    claim = claim_path(args.ledger, dataset['test']['sha256'])
    if claim.exists():  # friendly early refusal; create_claim's exclusive create is the real guard
        existing = read(claim)
        raise SystemExit('TEST set already %s (%s); one final per TEST set' % (
            existing['status'], existing.get('reason') or existing.get('created')))
    output = fresh(args.output)
    create_claim(claim, dict(status='claimed', created=now(), dataset=dataset['name'],
                             freeze_sha256=freeze_sha, output=str(output)))
    proc = run_worker(dict(mode='final', train_path=dataset['train']['path'], test_path=dataset['test']['path'],
                           split_seed=frozen['split_seed'], fit_rows=frozen['final_fit'], model=selected['model'],
                           params=selected['params'], base=base))
    (output / 'worker.log').write_text(proc.stderr)
    if proc.returncode:
        sys.stderr.write('Final failed after the TEST claim; the claim stands.\n' + proc.stderr)
        raise SystemExit(1)
    run = json.loads(proc.stdout)
    metrics = classification_metrics(run['truth'], run['predicted'], run['classes'])
    write(output / 'predictions.json', [dict(index=i, label=t, prediction=p)
                                        for i, (t, p) in enumerate(zip(run['truth'], run['predicted']))])
    result = dict(tool='sealedbench', version=__version__, created=now(), dataset=dataset['name'],
                  test_sha256=dataset['test']['sha256'], freeze_sha256=freeze_sha, candidate=selected['name'],
                  final_fit=frozen['final_fit'], fit_rows=run['fit_rows'], fit_seconds=run['fit_seconds'],
                  predict_seconds=run['predict_seconds'], peak_rss_bytes=run['peak_rss_bytes'],
                  wilson_95=wilson_95(metrics['correct'], metrics['count'])) | metrics
    write(output / 'final.json', result)
    os.chmod(claim, 0o644)
    write(claim, read(claim) | dict(status='scored', scored=now(), final_sha256=file_sha256(output / 'final.json')),
          exclusive=False)
    os.chmod(claim, 0o444)
    print(json.dumps(dict(status='scored', candidate=selected['name'], accuracy=result['accuracy'],
                          wilson_95=result['wilson_95'])))


def close(args):
    create_claim(claim_path(args.ledger, file_sha256(args.test)),
                 dict(status='closed', created=now(), reason=args.reason, test_path=str(Path(args.test).resolve())))
    print(json.dumps(dict(status='closed', test_sha256=file_sha256(args.test))))


def compare(args):
    a, b = read(Path(args.a) / 'final.json'), read(Path(args.b) / 'final.json')
    if a['test_sha256'] != b['test_sha256']:
        raise SystemExit('Paired comparison requires the same TEST set')
    pa, pb = read(Path(args.a) / 'predictions.json'), read(Path(args.b) / 'predictions.json')
    if [(r['index'], r['label']) for r in pa] != [(r['index'], r['label']) for r in pb]:
        raise SystemExit('Prediction rows do not align')
    a_only = sum(x['prediction'] == x['label'] != y['prediction'] for x, y in zip(pa, pb))
    b_only = sum(y['prediction'] == y['label'] != x['prediction'] for x, y in zip(pa, pb))
    print(json.dumps(dict(count=len(pa), a_correct=sum(r['prediction'] == r['label'] for r in pa),
                          b_correct=sum(r['prediction'] == r['label'] for r in pb), a_only_correct=a_only,
                          b_only_correct=b_only, exact_mcnemar_p=exact_mcnemar(a_only, b_only))))


def main():
    parser = argparse.ArgumentParser(prog='sealedbench', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('register', help='record a dataset by file identity')
    for flag in ['--name', '--train', '--test', '--output']:
        command.add_argument(flag, required=True)
    command = commands.add_parser('develop', help='score candidates on a TRAIN-only development split')
    for flag in ['--dataset', '--candidates', '--output']:
        command.add_argument(flag, required=True)
    command = commands.add_parser('freeze', help='apply the declared selection rule')
    for flag in ['--development', '--output']:
        command.add_argument(flag, required=True)
    command = commands.add_parser('final', help='score the frozen candidate on TEST, once')
    for flag in ['--freeze', '--ledger', '--output']:
        command.add_argument(flag, required=True)
    command = commands.add_parser('close', help='record a TEST set already used outside the harness')
    for flag in ['--ledger', '--test', '--reason']:
        command.add_argument(flag, required=True)
    command = commands.add_parser('compare', help='paired exact McNemar test of two finals')
    for flag in ['--a', '--b']:
        command.add_argument(flag, required=True)
    args = parser.parse_args()
    globals()[args.command](args)
