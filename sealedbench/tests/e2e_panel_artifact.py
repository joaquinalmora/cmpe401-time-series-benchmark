"""Synthetic installed-format proof for importing a frozen external-panel classifier.

Rehearse development replay, mismatched evidence or weights, one-shot final
predictions with no fit, and rejection of post-freeze changes before a claim.
Run once per numerical environment. No historical data or weights are used.
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(kind, directory, signals, labels):
    if kind == 'MiniRocket':
        import joblib
        from sklearn.linear_model import RidgeClassifier
        from sklearn.preprocessing import StandardScaler
        from sktime.transformations.rocket import MiniRocket
        transform = MiniRocket(num_kernels=84, n_jobs=1, random_state=401)
        features = transform.fit_transform(signals[:, None, :])
        scaler = StandardScaler(with_mean=False).fit(features)
        ridge = RidgeClassifier().fit(scaler.transform(features), labels)
        path = directory / 'model.joblib'
        joblib.dump(dict(transform=transform, scaler=scaler, ridge=ridge), path)

        def predict(x):
            return ridge.predict(scaler.transform(transform.transform(x[:, None, :])))
    else:
        import keras
        model = keras.Sequential([keras.Input((signals.shape[1], 1)), keras.layers.Flatten(),
                                  keras.layers.Dense(2, use_bias=False)])
        weights = np.zeros((signals.shape[1], 2), dtype=np.float32)
        weights[0] = [-1, 1]
        model.layers[-1].set_weights([weights])
        path = directory / 'best.keras'
        model.save(path)

        def predict(x):
            return np.asarray(model(x[:, :, None], training=False)).argmax(1)
    return path, predict


def run(kind, directory):
    directory.mkdir(parents=True)
    primary = directory / 'fit'
    primary.mkdir()
    rng = np.random.default_rng(401)
    labels = np.tile([0, 1], 12)
    x = rng.normal(size=(24, 32)).astype('float32')
    x[:, 0] = np.where(labels, 2., -2.)
    held = rng.normal(size=(8, 32)).astype('float32')
    held[:, 0] = np.tile([-1., 1.], 4)
    fit_count = 18
    path, predict = fixture(kind, primary, x[:fit_count], labels[:fit_count])
    dev = predict(x[fit_count:]).tolist()
    expected = predict(held).tolist()
    np.savetxt(directory / 'TRAIN.tsv', np.column_stack((2 * labels - 1, x)), delimiter='\t')
    np.savetxt(directory / 'TEST.tsv', np.column_stack((np.tile([-1, 1], 4), held)), delimiter='\t')
    packages = (['sktime', 'numba', 'llvmlite', 'numpy', 'scikit-learn', 'scipy', 'threadpoolctl', 'joblib', 'pandas']
                if kind == 'MiniRocket' else ['keras', 'tensorflow', 'numpy'])
    versions = {package: metadata.version(package) for package in packages}
    result = dict(status='complete', model=kind, seed=401, dataset='Toy', classes=[-1., 1.],
                  config=dict(versions=versions),
                  input_shape=[32, 1], train_sha256=sha(directory / 'TRAIN.tsv'), test_scored=False,
                  train_count=fit_count, development_ids=list(range(fit_count, len(x))), development_predictions=dev)
    record = primary / 'result.json'
    record.write_text(json.dumps(result))
    env = dict(os.environ, PYTHONPATH=str(PACKAGE / 'src'), PYTHONDONTWRITEBYTECODE='1',
               KERAS_BACKEND='unsupported-fixture-backend')

    def invoke(label, *args, error=None):
        p = subprocess.run([sys.executable, '-B', '-m', 'sealedbench', *args], cwd=directory,
                           env=env, capture_output=True, text=True, timeout=180)
        (directory / (label + '.log')).write_text(p.stdout + p.stderr)
        if error is None:
            assert p.returncode == 0, p.stderr
        else:
            assert p.returncode and error in p.stderr, p.stderr

    invoke('register', 'register', '--name', 'Toy', '--train', 'TRAIN.tsv', '--test', 'TEST.tsv', '--output', 'toy.json')
    options = ['freeze-panel', '--dataset', 'toy.json', '--fit', 'fit', '--artifact-sha256', sha(path)]
    record.write_text(json.dumps(dict(result, config=dict(versions=versions | {'numpy': '0.0-fixture'}))))
    invoke('wrong-runtime', *options, '--output', 'wrong-runtime', error='runtime differs from original fit')
    record.write_text(json.dumps(dict(result, development_predictions=[1 - v for v in dev])))
    invoke('wrong-replay', *options, '--output', 'rejected', error='development predictions')
    assert not (directory / 'rejected/freeze.json').exists()
    record.write_text(json.dumps(result))
    invoke('freeze', *options, '--output', 'frozen')
    args = ['final', '--freeze', 'frozen', '--ledger', 'ledger']
    saved = path.read_bytes()
    path.write_bytes(saved + b'changed')
    invoke('changed', *args, '--output', 'bad', error='artifact changed')
    assert not (directory / 'ledger').exists()
    path.write_bytes(saved)
    invoke('final', *args, '--output', 'scored')
    final = json.loads((directory / 'scored/final.json').read_text())
    predictions = json.loads((directory / 'scored/predictions.json').read_text())
    assert [row['prediction'] for row in predictions] == expected
    assert final['fit_rows'] == 0 and final['fit_seconds'] == 0 and final['artifact_sha256'] == sha(path)
    invoke('repeat', *args, '--output', 'again', error='already scored')
    receipt = dict(status='passed', synthetic=True, model=kind, fit_rows_during_final=0,
                   development_replayed=len(dev), final_rows=len(expected), predictions=expected,
                   checks=['original runtime mismatch refused', 'mismatched development replay refused',
                           'changed artifact refused before claim',
                           'saved predictions reproduced', 'repeat final refused'])
    (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['M', 'MiniRocket'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.output.resolve())
