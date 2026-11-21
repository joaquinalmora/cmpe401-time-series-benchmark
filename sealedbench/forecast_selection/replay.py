"""Compare GDP forecast selection on as-issued and revised inputs with fixed first-release targets."""
import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re

MODELS = ('persistence', 'mean_two')
VIEWS = ('as_of', 'revised')
MIN_HISTORY = 3


@dataclass(frozen=True)
class Release:
    day: date
    value: Decimal


def quarter_id(name):
    parsed = re.fullmatch(r'(\d{4})Q([1-4])', name)
    if not parsed:
        raise ValueError(f'Expected YYYYQn, got {name!r}')
    return 4 * int(parsed[1]) + int(parsed[2]) - 1


def quarter_name(index):
    year, quarter = divmod(index, 4)
    return f'{year:04d}Q{quarter + 1}'


def load(path, start, end):
    index = range(quarter_id(start), quarter_id(end) + 1)
    if len(index) < MIN_HISTORY + 3:
        raise ValueError('Need at least six consecutive quarters for three training origins and one outer issue')
    archive = {quarter_name(i): {} for i in index}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            quarter, edition = row['quarter'], row['edition']
            if quarter not in archive or edition not in ('advance', 'third') or edition in archive[quarter]:
                raise ValueError(f'Unexpected or duplicate {quarter} {edition}')
            release = Release(date.fromisoformat(row['published_on']), Decimal(row['growth_pct']))
            if not row['source_url'] or not release.value.is_finite():
                raise ValueError(f'Missing source or nonfinite value at {quarter} {edition}')
            archive[quarter][edition] = release
    for quarter, releases in archive.items():
        if set(releases) != {'advance', 'third'}:
            raise ValueError(f'Missing release for {quarter}')
        if releases['advance'].day >= releases['third'].day:
            raise ValueError(f'Editions out of order at {quarter}')
    return archive


def forecast(current, previous):
    return dict(persistence=current, mean_two=(current + previous) / 2)


def historical_issues(archive):
    quarters = list(archive)
    issues = []
    for before, current, after in zip(quarters, quarters[1:], quarters[2:]):
        previous = archive[before]['third']
        advance, third = archive[current]['advance'], archive[current]['third']
        target = archive[after]['advance']
        day = advance.day + timedelta(days=1)
        if previous.day > day:
            raise ValueError(f'{before} third not available on {day}')
        if not day < min(third.day, target.day):
            raise ValueError(f'Current third or future target already available on {day}')
        predictions = dict(as_of=forecast(advance.value, previous.value), revised=forecast(third.value, previous.value))
        losses = {view: {model: abs(value - target.value) for model, value in preds.items()}
                  for view, preds in predictions.items()}
        issues.append(dict(issue=day, issue_quarter=current, previous_quarter=before, prior_third_date=previous.day,
                           prior_third=previous.value, advance_date=advance.day, advance=advance.value,
                           third_date=third.day, third=third.value, target_quarter=after, target_advance_date=target.day,
                           target_advance=target.value, forecasts=predictions, absolute_errors=losses))
    return issues


def mae_values(history, view):
    totals = {model: sum(row['absolute_errors'][view][model] for row in history) for model in MODELS}
    choice = min(MODELS, key=totals.__getitem__)  # first model breaks ties on the exact total
    return choice, {model: total / len(history) for model, total in totals.items()}


def replay(issues):
    decisions = []
    for i in range(MIN_HISTORY, len(issues)):
        current = issues[i]
        history = issues[:i]
        if any(row['target_advance_date'] > current['issue'] for row in history):
            raise ValueError(f"Training label still unavailable at {current['issue']}")
        decision = {k: current[k] for k in ('issue', 'issue_quarter', 'target_quarter', 'target_advance',
                                            'target_advance_date')}
        decision.update(completed_origins=i, latest_training_label_date=max(row['target_advance_date'] for row in history))
        for view in VIEWS:
            choice, development_mae = mae_values(history, view)
            decision[view] = dict(choice=choice, history_mae=development_mae,
                                  deployed_prediction=current['forecasts']['as_of'][choice],
                                  deployed_absolute_error=current['absolute_errors']['as_of'][choice])
        decisions.append(decision)
    outer_mae = {v: sum(d[v]['deployed_absolute_error'] for d in decisions) / len(decisions) for v in VIEWS}
    return decisions, dict(paired_predictions=len(issues), selection_origins=len(decisions),
                           choice_changes=sum(d['as_of']['choice'] != d['revised']['choice'] for d in decisions),
                           outer_mae=outer_mae, full_history_candidate_mae={v: mae_values(issues, v)[1] for v in VIEWS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--releases', required=True, type=Path, help='CSV with both editions for each quarter')
    parser.add_argument('--start', required=True, help='first archive quarter, e.g. 2022Q1')
    parser.add_argument('--end', required=True, help='last archive quarter, inclusive')
    parser.add_argument('--output', required=True, type=Path, help='unused JSON filename')
    args = parser.parse_args()
    try:
        archive = load(args.releases, args.start, args.end)
        issues = historical_issues(archive)
        decisions, summary = replay(issues)
        report = dict(schema='sealedbench.gdp-selection.v1', archive_sha256=hashlib.sha256(args.releases.read_bytes()).hexdigest(),
                      start=args.start, end=args.end, horizon_quarters=1, minimum_history=MIN_HISTORY,
                      label='advance', loss='absolute error in percentage points', tie_break=MODELS[0],
                      summary=summary, decisions=decisions, historical_issues=issues)
        with args.output.open('x') as stream:
            stream.write(json.dumps(report, indent=2, default=str) + '\n')
    except (KeyError, ValueError, OSError, InvalidOperation) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')
    print(json.dumps(summary, default=str))


if __name__ == '__main__':
    main()
