"""Short CPU throughput sample; no full training or held-out scoring."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', KERAS_HOME=str(ROOT/'data/keras-cache'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['transformer','lstm'], required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'outputs') or (output/'result.json').exists():
        raise ValueError('Use a fresh output directory within the project')
    overall = time.perf_counter()
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    from keras import layers
    import numpy as np
    keras.utils.set_random_seed(401)
    protocol = args.protocol.resolve()
    receipt = json.loads((protocol/'e2e-receipt.json').read_text())
    if hashlib.sha256((protocol/'protocol-data.npz').read_bytes()).hexdigest() != receipt['derivative_sha256']:
        raise ValueError('Protocol derivative differs from its E2E receipt')
    data = np.load(protocol/'protocol-data.npz')
    rng = np.random.default_rng(401)
    if args.model == 'transformer':
        batch, steps = 8, 24
        raw_path = ROOT/'data/forda/FordA_TRAIN.tsv'
        audit = json.loads((ROOT/'reports/data-audit.json').read_text())
        expected = next(r['sha256'] for r in audit['files'] if r['path']=='data/forda/FordA_TRAIN.tsv')
        if hashlib.sha256(raw_path.read_bytes()).hexdigest() != expected:
            raise ValueError('FordA data changed')
        raw = np.loadtxt(raw_path, delimiter='\t')
        ids = rng.choice(data['forda_train'], batch*steps, replace=False)
        x = raw[ids,1:,None].astype('float32')
        y = (raw[ids,0]==1).astype('int32')
        notebook = ROOT/'notebooks/01_forda_transformer.ipynb'
        manifest = json.loads((ROOT/'notebooks/sources.json').read_text())
        expected = next(r['prepared_sha256'] for r in manifest['files'] if r['local']==notebook.name)
        if hashlib.sha256(notebook.read_bytes()).hexdigest()!=expected:
            raise ValueError('Architecture source changed')
        funcs=[]
        for cell in json.loads(notebook.read_text())['cells']:
            if cell['cell_type']=='code':
                funcs.extend(n for n in ast.parse(''.join(cell['source'])).body if isinstance(n,ast.FunctionDef) and n.name in {'transformer_encoder','build_model'})
        namespace={'keras':keras,'layers':layers,'n_classes':2}
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'pinned_architecture','exec'),namespace)
        model=namespace['build_model']((500,1),head_size=256,num_heads=4,ff_dim=4,num_transformer_blocks=4,mlp_units=[128],mlp_dropout=.4,dropout=.25)
        model.compile(optimizer=keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy')
        epoch_examples=len(data['forda_train'])
        max_epochs=150
        recipe_note='Original architecture; batch8 measured, upstream batch64 unmeasured. Any batch change must be disclosed in reproduction.'
    else:
        batch,steps=256,32
        ids=rng.choice(data['weather_train'],batch*steps,replace=False)
        features=(data['weather_features']-data['mean'])/data['std']
        x=features[ids[:,None]+np.arange(-119,1)].astype('float32')
        y=features[ids+12,1:2].astype('float32')
        inputs=keras.Input(shape=(120,7))
        model=keras.Model(inputs,layers.Dense(1)(layers.LSTM(32)(inputs)))
        model.compile(optimizer=keras.optimizers.Adam(.001),loss='mse')
        epoch_examples=len(data['weather_train'])
        max_epochs=10
        recipe_note='Original architecture and batch256; cleaned hourly common-target subset, not raw notebook data pipeline.'
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.savez(output/'selected-training-rows.npz',indices=ids)
    before=[a.copy() for a in model.get_weights()]
    times=[]; losses=[]; start=time.perf_counter()
    for index in range(steps):
        if time.perf_counter()-start > 150:
            break
        begin=time.perf_counter()
        loss=float(model.train_on_batch(x[index*batch:(index+1)*batch],y[index*batch:(index+1)*batch]))
        times.append(time.perf_counter()-begin);losses.append(loss)
        if not np.isfinite(loss): raise ValueError('Nonfinite training loss')
    train_seconds=time.perf_counter()-start
    changed=any(not np.array_equal(a,b) for a,b in zip(before,model.get_weights()))
    steady=times[2:]
    quantile=np.quantile(steady,[.1,.5,.9])
    epoch_batches=math.ceil(epoch_examples/batch)
    result={'purpose':'local_throughput_only_not_baseline_quality','model':args.model,'device':'CPU','cpu_threads':2,'seed':401,'batch_size':batch,'max_planned_steps':steps,'optimizer_steps':int(model.optimizer.iterations.numpy()),'examples_processed':len(times)*batch,'weights_changed':changed,'finite_loss':bool(np.isfinite(losses).all()),'official_test_scored':False,'parameters':model.count_params(),'input_shape':list(x.shape[1:]),'warmup_batch_seconds':times[:2],'steady_batch_seconds':steady,'steady_p10_median_p90_seconds':quantile.tolist(),'batch_losses':losses,'train_seconds':train_seconds,'total_seconds_including_imports':time.perf_counter()-overall,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'protocol_sha256':receipt['derivative_sha256'],'protocol_directory':str(protocol),'measured_recipe':recipe_note,'projection':{'train_examples_per_epoch':epoch_examples,'batches_per_epoch_at_measured_batch':epoch_batches,'training_only_seconds_per_epoch_p10_median_p90':(quantile*epoch_batches).tolist(),'maximum_epochs':max_epochs,'training_only_seconds_at_maximum_epochs_p10_median_p90':(quantile*epoch_batches*max_epochs).tolist(),'exclusions':['validation','dataset iteration and disk I/O','startup and tracing','checkpointing','thermal slowdown over long runs'],'warning':'Short CPU sampling; projections are arithmetic estimates, not confidence intervals or measured full epochs.'},'versions':{'tensorflow':tf.__version__,'keras':keras.__version__,'numpy':np.__version__}}
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['model','optimizer_steps','train_seconds','peak_process_rss_bytes','projection']},indent=2))


if __name__=='__main__':
    main()
