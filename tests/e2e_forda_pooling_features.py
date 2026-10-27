"""Pooling regression: zero-mean sequences must retain their temporal features."""
import json
import os
from pathlib import Path
import sys
os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from forda_pooling_model import build
import keras
import numpy as np
keras.utils.set_random_seed(401)
x = np.zeros((2,500,1), dtype='float32')
x[0,:250,0], x[0,250:,0] = 1, -1
x[1,::2,0], x[1,1::2,0] = 1, -1
results = {}
for corrected in (False, True):
    keras.backend.clear_session()
    keras.utils.set_random_seed(401)
    model = build(keras, ROOT/'notebooks/01_forda_transformer.ipynb', corrected)
    pooling = next(layer for layer in model.layers if isinstance(layer, keras.layers.GlobalAveragePooling1D))
    features = keras.Model(model.input, pooling.output)(x, training=False).numpy()
    if corrected:
        assert features.shape == (2,500)
        assert np.max(np.abs(features[0]-features[1])) > 1
    else:
        assert features.shape == (2,1)
        np.testing.assert_allclose(features[0], features[1], atol=1e-6)
    results['corrected' if corrected else 'source'] = {'feature_shape': list(features.shape), 'between_sequence_max_difference': float(np.max(np.abs(features[0]-features[1])))}
print(json.dumps({'passed': True, 'checks': results}, indent=2))
