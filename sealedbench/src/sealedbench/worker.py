"""One candidate fit in a fresh process.

In development mode an audit hook is installed before any data or candidate code
loads. It refuses opening the sealed TEST file by any path that resolves to it
(including symlinks and hard links) and any network connection. The hook cannot
be removed, and a violation aborts the whole development run even if the
candidate catches the exception. A byte-for-byte copy made before the run is
outside what the hook can detect.
"""
import json
import os
from pathlib import Path
import resource
import sys
import time

VIOLATION_EXIT = 3


def seal(test_path):
    target = os.stat(test_path)
    sealed = (target.st_dev, target.st_ino)
    violations = []

    def refuse(reason):
        violations.append(reason)
        sys.stderr.write('SEALED: ' + reason + '\n')
        sys.stderr.flush()
        os._exit(VIOLATION_EXIT)

    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            try:
                info = os.stat(args[0])
            except OSError:
                return
            if (info.st_dev, info.st_ino) == sealed:
                refuse('candidate opened the sealed TEST file')
        elif event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
            refuse('network access during development')

    sys.addaudithook(hook)


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else value * 1024


def main():
    job = json.loads(sys.stdin.read())
    if job['mode'] in ('development', 'panel_replay'):
        seal(job['test_path'])
    if job['mode'] in ('panel_replay', 'panel_final'):
        from .panel import evaluate
        print(json.dumps(evaluate(job)))
        return
    import numpy as np
    from .core import load_ucr, development_split
    from .models import build
    labels, x = load_ucr(job['train_path'])
    classes, y, train, development, _ = development_split(labels, x, job['split_seed'])
    fit_rows = list(range(len(y))) if job['fit_rows'] == 'full_train' else train
    if job['mode'] == 'development':
        evaluate_x, evaluate_y = x[development], y[development]
    else:
        test_labels, evaluate_x = load_ucr(job['test_path'])
        unknown = set(test_labels) - set(classes)
        if unknown:
            raise ValueError('TEST has labels absent from TRAIN: ' + ', '.join(sorted(unknown)))
        evaluate_y = np.array([classes.index(c) for c in test_labels])
    os.chdir(job['base'])
    model = build(job['model'], job['params'], job['base'])
    start = time.perf_counter()
    model.fit(x[fit_rows], y[fit_rows])
    fitted = time.perf_counter()
    predicted = [int(p) for p in model.predict(evaluate_x)]
    finished = time.perf_counter()
    if len(predicted) != len(evaluate_y) or not all(0 <= p < len(classes) for p in predicted):
        raise ValueError('Candidate must return one class index per evaluated series')
    print(json.dumps(dict(classes=classes, truth=evaluate_y.tolist(), predicted=predicted,
                          fit_rows=len(fit_rows), fit_seconds=fitted - start, predict_seconds=finished - fitted,
                          peak_rss_bytes=peak_rss_bytes())))


if __name__ == '__main__':
    main()
