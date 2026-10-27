"""Explicit pooling ablation; the pinned notebook and original runner stay intact.

channels_first pooling retains 500 temporal features for (N,500,1) input.
It does not fix the singleton-channel normalization in the attention branches;
this ablation must not be described as evidence of learned attention.
"""
import ast
import json


def build(keras, notebook, corrected=True):
    functions = []
    for cell in json.loads(notebook.read_text())['cells']:
        if cell['cell_type'] == 'code':
            functions.extend(node for node in ast.parse(''.join(cell['source'])).body
                if isinstance(node, ast.FunctionDef) and node.name in {'transformer_encoder', 'build_model'})
    module = ast.Module(body=functions, type_ignores=[])
    poolings = [node for node in ast.walk(module) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'GlobalAveragePooling1D']
    assert len(poolings) == 1
    data_format = next(keyword for keyword in poolings[0].keywords if keyword.arg == 'data_format')
    assert isinstance(data_format.value, ast.Constant) and data_format.value.value == 'channels_last'
    if corrected:
        data_format.value.value = 'channels_first'
    namespace = {'keras': keras, 'layers': keras.layers, 'n_classes': 2}
    exec(compile(module, str(notebook), 'exec'), namespace)
    return namespace['build_model']((500, 1), head_size=256, num_heads=4, ff_dim=4,
        num_transformer_blocks=4, mlp_units=[128], mlp_dropout=.4, dropout=.25)
