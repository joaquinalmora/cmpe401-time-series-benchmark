"""Patch Transformer (PT) and its no-attention control (PM) for FordA; docs/forda-round2-protocol.md."""
import keras
from keras import layers

from forda_study_models import FixedPosition

PATCHES, PATCH, WIDTH, BLOCKS = 25, 20, 64, 3


def build(arm, seed):
    if arm not in {'PT', 'PM'}:
        raise ValueError(f'Unknown arm {arm!r}')
    keras.utils.set_random_seed(seed)
    inputs = keras.Input((500, 1), name='signal')
    x = layers.Reshape((PATCHES, PATCH), name='patches')(inputs)
    x = layers.Dense(WIDTH, name='patch_embedding')(x)
    x = FixedPosition(length=PATCHES, width=WIDTH, name='positions')(x)
    for block in range(BLOCKS):
        prefix = f'block{block}'
        branch = layers.LayerNormalization(epsilon=1e-6, name=prefix + '_norm1')(x)
        if arm == 'PT':
            branch = layers.MultiHeadAttention(4, 16, dropout=.1, name=prefix + '_attention')(branch, branch)
        else:
            branch = layers.Dense(WIDTH, activation='relu', name=prefix + '_patch_hidden')(branch)
            branch = layers.Dense(WIDTH, name=prefix + '_patch_output')(branch)
        branch = layers.Dropout(.1, name=prefix + '_dropout1')(branch)
        x = layers.Add(name=prefix + '_add1')([x, branch])
        branch = layers.LayerNormalization(epsilon=1e-6, name=prefix + '_norm2')(x)
        branch = layers.Dense(128, activation='relu', name=prefix + '_ff_hidden')(branch)
        branch = layers.Dropout(.1, name=prefix + '_dropout2')(branch)
        branch = layers.Dense(WIDTH, name=prefix + '_ff_output')(branch)
        branch = layers.Dropout(.1, name=prefix + '_dropout3')(branch)
        x = layers.Add(name=prefix + '_add2')([x, branch])
    x = layers.LayerNormalization(epsilon=1e-6, name='final_norm')(x)
    x = layers.GlobalAveragePooling1D(name='patch_average')(x)
    outputs = layers.Dense(2, activation='softmax', name='class_output')(x)
    return keras.Model(inputs, outputs, name=f'forda_patch_{arm}')
