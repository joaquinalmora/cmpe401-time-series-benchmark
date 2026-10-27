"""Reference classifiers. Any object with fit(x, y) and predict(x) works as a candidate."""
import importlib.util
from pathlib import Path


class Majority:
    def fit(self, x, y):
        import numpy as np
        self.label = int(np.argmax(np.bincount(y)))
        return self

    def predict(self, x):
        return [self.label] * len(x)


class NearestNeighbor:
    """1-NN with Euclidean distance; ties go to the earliest training row."""

    def __init__(self, znormalize=True):
        self.znormalize = znormalize

    def _prepare(self, x):
        import numpy as np
        if not self.znormalize:
            return x
        std = x.std(axis=1, keepdims=True)
        return np.divide(x - x.mean(axis=1, keepdims=True), std, out=np.zeros_like(x), where=std > 0)

    def fit(self, x, y):
        self.x, self.y = self._prepare(x), y
        return self

    def predict(self, x):
        q = self._prepare(x)
        distance = (q * q).sum(1)[:, None] - 2 * q @ self.x.T + (self.x * self.x).sum(1)[None, :]
        return self.y[distance.argmin(axis=1)].tolist()


class Ridge:
    """One-vs-rest ridge regression on standardized time points."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        import numpy as np
        self.mean, std = x.mean(0), x.std(0)
        self.std = np.where(std > 0, std, 1.0)
        z = (x - self.mean) / self.std
        targets = np.eye(y.max() + 1)[y] * 2 - 1
        self.offset = targets.mean(0)
        self.weights = np.linalg.solve(z.T @ z + self.alpha * np.eye(z.shape[1]), z.T @ (targets - self.offset))
        return self

    def predict(self, x):
        return (((x - self.mean) / self.std) @ self.weights + self.offset).argmax(axis=1).tolist()


BUILTINS = {'majority': Majority, 'nearest_neighbor': NearestNeighbor, 'ridge': Ridge}


def source_path(spec, base):
    """The file whose bytes define this candidate's code."""
    kind, _, rest = spec.partition(':')
    if kind == 'builtin':
        if rest not in BUILTINS:
            raise ValueError('Unknown builtin model: ' + rest)
        return Path(__file__).resolve()
    if kind == 'file':
        path, _, name = rest.rpartition(':')
        if not path or not name:
            raise ValueError('File candidates use file:path.py:ClassName')
        return (Path(base) / path).resolve()
    raise ValueError('Model must be builtin:<name> or file:<path>:<Class>')


def build(spec, params, base):
    kind, _, rest = spec.partition(':')
    if kind == 'builtin':
        return BUILTINS[rest](**params)
    path = source_path(spec, base)
    name = rest.rpartition(':')[2]
    module_spec = importlib.util.spec_from_file_location('sealedbench_candidate', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name)(**params)
