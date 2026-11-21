"""Inference-only adapter for the three classifiers saved by run_external_panel.py."""
from importlib import metadata
import platform

from .core import file_sha256, load_ucr

FILENAMES = {'M': 'best.keras', 'FCN': 'best.keras', 'MiniRocket': 'model.joblib'}


def verify_runtime(versions):
    for name, expected in versions.items():
        actual = metadata.version(name)
        if actual != expected:
            raise ValueError(f'Panel runtime differs from original fit: {name} {actual} (expected {expected})')


def check_identity(artifact):
    if file_sha256(artifact['path']) != artifact['sha256']:
        raise ValueError('Saved panel artifact changed')
    verify_runtime(artifact['package_versions'])
    if file_sha256(__file__) != artifact['adapter_sha256'] or artifact['python'] != platform.python_version():
        raise ValueError('Saved panel adapter or Python runtime changed')


def load_predictor(artifact):
    import numpy as np
    if artifact['model'] == 'MiniRocket':
        import joblib
        parts = joblib.load(artifact['path'])

        def predict(batch):
            features = parts['transform'].transform(batch[:, None, :])
            return parts['ridge'].predict(parts['scaler'].transform(features))
    else:
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        import keras
        model = keras.models.load_model(artifact['path'], compile=False)

        def predict(batch):
            scores = np.asarray(model(batch[:, :, None], training=False))
            if scores.shape != (len(batch), len(artifact['classes'])) or not np.isfinite(scores).all():
                raise ValueError('Invalid probabilities in saved panel prediction')
            return scores.argmax(axis=1)
    return predict


def evaluate(job):
    import time
    import numpy as np
    from .worker import peak_rss_bytes
    artifact = job['artifact']
    check_identity(artifact)
    predict = load_predictor(artifact)
    labels, series = load_ucr(job['evaluate_path'])
    if series.shape[1] != artifact['length']:
        raise ValueError('Series length differs from the fitted panel model')
    if job['mode'] == 'panel_replay':
        rows = job['development_ids']
        series = series[rows]
        labels = [labels[i] for i in rows]
    classes = artifact['classes']
    truth = [classes.index(label) for label in labels]
    series = series.astype(np.float32)
    batch_size = {'M': 8, 'FCN': 32, 'MiniRocket': 128}[artifact['model']]
    start = time.perf_counter()
    predicted = np.concatenate([predict(series[i:i + batch_size]) for i in range(0, len(series), batch_size)])
    elapsed = time.perf_counter() - start
    if (predicted.shape != (len(series),) or not np.issubdtype(predicted.dtype, np.integer)
            or np.any(predicted < 0) or np.any(predicted >= len(classes))):
        raise ValueError('Expected one valid class index for each series')
    return dict(classes=classes, truth=truth, predicted=predicted.tolist(), fit_rows=0, fit_seconds=0.,
                predict_seconds=elapsed, peak_rss_bytes=peak_rss_bytes())
