"""Data identity, the TRAIN-only development split and interval statistics."""
import hashlib
import json
import math
from pathlib import Path


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _label(token):
    value = float(token)
    return str(int(value)) if value.is_integer() else token


def load_ucr(path):
    """UCR text format: one series per line, label first, tab- or comma-separated."""
    import numpy as np
    labels, rows = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.replace(',', '\t').split('\t')
        labels.append(_label(fields[0]))
        rows.append([float(v) for v in fields[1:]])
    if len({len(r) for r in rows}) != 1:
        raise ValueError('Equal-length series required: ' + str(path))
    x = np.asarray(rows, dtype='float64')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite values in ' + str(path))
    return labels, x


def development_split(labels, x, seed):
    """Stratified 20% development split of TRAIN; exact duplicate series stay on one side."""
    import numpy as np
    classes = sorted(set(labels), key=lambda c: (float(c), c))
    y = np.array([classes.index(c) for c in labels])
    target = math.ceil(len(y) * .2)
    counts = np.bincount(y, minlength=len(classes))
    fraction = counts * target / len(y)
    allocation = np.floor(fraction).astype(int)
    for i in sorted(range(len(classes)), key=lambda i: (-(fraction[i] - allocation[i]), i))[:target - int(allocation.sum())]:
        allocation[i] += 1
    groups = {}
    for i, row in enumerate(x):
        groups.setdefault((y[i], row.tobytes()), []).append(i)
    rng = np.random.default_rng(seed)
    development = []
    for label, want in enumerate(allocation):
        members = [g for k, g in groups.items() if k[0] == label]
        taken = 0
        for index in rng.permutation(len(members)):
            group = members[index]
            if taken + len(group) <= want:
                development.extend(group)
                taken += len(group)
        if not 0 < taken < counts[label]:
            raise ValueError('Every class needs rows in both train and development partitions')
    if any(len({y[i] for i in g}) > 1 for g in _by_series(x).values()):
        raise ValueError('An identical series carries different labels in TRAIN')
    development = sorted(development)
    train = sorted(set(range(len(y))) - set(development))
    summary = dict(seed=seed, train=len(train), development=len(development),
                   development_class_counts={classes[i]: int(allocation[i]) for i in range(len(classes))},
                   duplicate_groups_kept_together=sum(len(g) > 1 for g in groups.values()),
                   indices_sha256=json_sha256([train, development]))
    return classes, y, train, development, summary


def _by_series(x):
    groups = {}
    for i, row in enumerate(x):
        groups.setdefault(row.tobytes(), []).append(i)
    return groups


def classification_metrics(truth, predicted, classes):
    n = len(classes)
    confusion = [[0] * n for _ in range(n)]
    for t, p in zip(truth, predicted):
        confusion[t][p] += 1
    recall = [confusion[i][i] / sum(confusion[i]) if sum(confusion[i]) else None for i in range(n)]
    present = [r for r in recall if r is not None]
    correct = sum(confusion[i][i] for i in range(n))
    return dict(correct=correct, count=len(truth), accuracy=correct / len(truth),
                balanced_accuracy=sum(present) / len(present), confusion=confusion, class_recall=recall)


def wilson_95(correct, count):
    z = 1.959963984540054
    p = correct / count
    centre = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return [centre - half, centre + half]


def exact_mcnemar(a_only, b_only):
    """Two-sided exact binomial test on discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)
