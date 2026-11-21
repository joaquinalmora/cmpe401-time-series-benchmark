"""Replay the same forecast after changing only observations unavailable at issue time."""
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys

FIELDS = ('series', 'event_time', 'available_at', 'value')
KINDS = ('future_observation', 'late_release', 'late_revision')


def add_command(commands):
    parser = commands.add_parser('audit-forecast', help='check forecasts for dependence on unavailable information')
    parser.add_argument('--series', required=True, type=Path, help='vintage CSV (series, event_time, available_at, value)')
    parser.add_argument('--pipeline', required=True, help='trusted Python file:function(rows, origin, horizon)')
    parser.add_argument('--origins', required=True, nargs='+', type=int)
    parser.add_argument('--horizon', required=True, type=int)
    parser.add_argument('--unit', required=True, help='time unit for event, availability, forecast origin and horizon')
    parser.add_argument('--output', required=True, type=Path, help='new JSON report path')
    parser.add_argument('--atol', type=float, default=1e-9, help='absolute comparison tolerance')
    parser.add_argument('--rtol', type=float, default=1e-9, help='relative comparison tolerance')


def observations(path):
    rows, identities = [], set()
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(FIELDS):
            raise ValueError('Expected CSV columns ' + ', '.join(FIELDS))
        for row in reader:
            if None in row or any(row[name] in (None, '') for name in FIELDS):
                raise ValueError(f'Incomplete or extra CSV fields on line {reader.line_num}')
            row['event_time'] = int(row['event_time'])
            row['available_at'] = int(row['available_at'])
            row['value'] = float(row['value'])
            key = (row['series'], row['event_time'], row['available_at'])
            if key in identities or not math.isfinite(row['value']):
                raise ValueError(f'Duplicate vintage or nonfinite value on line {reader.line_num}')
            identities.add(key)
            rows.append(row)
    if not rows:
        raise ValueError('The archive contains no observations')
    return sorted(rows, key=lambda r: (r['available_at'], r['series'], r['event_time']))


def views(rows, origin):
    available = [r for r in rows if r['available_at'] <= origin]
    seen = set()
    groups = {kind: set() for kind in KINDS}
    for i, row in enumerate(rows):
        key = (row['series'], row['event_time'])
        if row['available_at'] > origin:
            if row['event_time'] > origin:
                kind = 'future_observation'
            elif key in seen:
                kind = 'late_revision'
            else:
                kind = 'late_release'
            groups[kind].add(i)
        seen.add(key)
    variants = {'full': rows, 'as_of': available}
    for kind, indexes in groups.items():
        if indexes:
            # A nonzero displacement even at zero. Use only hidden values.
            variants[kind] = [
                row | {'value': -row['value'] - 1.0 if row['value'] >= 0 else -row['value'] + 1.0}
                if i in indexes else row for i, row in enumerate(rows)
            ]
    return variants, {k: len(v) for k, v in groups.items()}


def worker():
    data = json.load(sys.stdin)
    path = Path(data['pipeline'])
    sys.path.insert(0, str(path.parent))
    random.seed(0)
    spec = importlib.util.spec_from_file_location('_sealedbench_forecast_adapter', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with contextlib.redirect_stdout(sys.stderr):
        spec.loader.exec_module(module)
        prediction = getattr(module, data['function'])(data['rows'], data['origin'], data['horizon'])
        result = float(prediction)
        if not math.isfinite(result):
            raise ValueError('forecast must be finite')
    print(json.dumps(result))


class ReplayError(Exception):
    """Forecast replay failed or varied across identical inputs."""


def predict(path, function, rows, origin, horizon, close):
    job = json.dumps(dict(pipeline=str(path), function=function, rows=rows, origin=origin, horizon=horizon))
    repeats = []
    for _ in range(2):
        try:
            run = subprocess.run([sys.executable, '-I', '-B', __file__], input=job, text=True,
                                 capture_output=True, timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise ReplayError('forecast exceeded 60 seconds') from exc
        if run.returncode:
            detail = run.stderr.strip().splitlines()
            raise ReplayError(detail[-1] if detail else f'process exited {run.returncode}')
        try:
            repeats.append(float(run.stdout))
        except ValueError as exc:
            raise ReplayError('worker did not emit a scalar forecast') from exc
    if not close(*repeats):
        raise ReplayError(f'identical-input replay varied: {repeats}')
    return repeats[0]


def audit_origin(rows, path, function, origin, args):
    variants, groups = views(rows, origin)
    results, problems = {}, {}

    def close(x, y):
        return math.isclose(x, y, rel_tol=args.rtol, abs_tol=args.atol)

    for name, data in variants.items():
        try:
            results[name] = predict(path, function, data, origin, args.horizon, close)
        except ReplayError as exc:
            problems[name] = str(exc)
    changed = [name for name, result in results.items()
               if name != 'full' and 'full' in results and not close(result, results['full'])]
    if problems:
        status = 'inconclusive'
    elif not any(groups.values()):
        status = 'unexercised'
    elif changed:
        status = 'changed'
    else:
        status = 'no_change_detected'
    return dict(origin=origin, target_time=origin + args.horizon, available_rows=len(variants['as_of']),
                unavailable_rows=len(rows) - len(variants['as_of']), hidden_by_kind=groups,
                **results, changed_interventions=changed, errors=problems, status=status)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_forecast(args):
    try:
        if args.horizon < 1 or any(not math.isfinite(t) or t < 0 for t in (args.atol, args.rtol)):
            raise ValueError('Horizon must be positive and tolerances finite and nonnegative')
        if args.output.exists():
            raise ValueError(f'Report already exists: {args.output}')
        filename, function = args.pipeline.rsplit(':', 1)
        path = Path(filename).resolve(strict=True)
        data = observations(args.series)
        inputs = dict(series_file=args.series.name, series_sha256=digest(args.series),
                      pipeline_file=path.name, function=function, pipeline_sha256=digest(path))
        origins = [audit_origin(data, path, function, origin, args) for origin in sorted(set(args.origins))]
        affected = [r['origin'] for r in origins if r['status'] == 'changed']
        incomplete = [r['origin'] for r in origins if r['status'] == 'inconclusive']
        unexercised = [r['origin'] for r in origins if r['status'] == 'unexercised']
        if incomplete or len(unexercised) == len(origins):
            status = 'inconclusive'
        elif affected:
            status = 'changed'
        else:
            status = 'no_change_detected'
        summary = dict(status=status, first_affected_origin=min(affected, default=None),
                       inconclusive_origins=incomplete, unexercised_origins=unexercised)
        report = dict(schema='sealedbench.forecast-audit.v1', inputs=inputs, horizon=args.horizon,
                      unit=args.unit, atol=args.atol, rtol=args.rtol, repeats_per_view=2,
                      archive_rows=len(data), origins=origins, **summary)
        with args.output.open('x') as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    except (OSError, ValueError) as exc:
        print(f'audit-forecast: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(summary))
    raise SystemExit({'no_change_detected': 0, 'changed': 1, 'inconclusive': 2}[status])


if __name__ == '__main__':
    worker()
