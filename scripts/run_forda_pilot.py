"""One bounded FordA Transformer epoch, using only the official TRAIN partition."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from run_weather import atomic_json,sha,supervise
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z'
STOP=False

def request_stop(signum,frame):
    global STOP
    STOP=True

def worker(out):
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',
        TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1',KERAS_HOME=str(ROOT/'data/keras-cache'))
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    from keras import layers
    import numpy as np
    keras.utils.set_random_seed(401)
    config=json.loads((out/'config.json').read_text())
    protocol=np.load(PROTOCOL/'protocol-data.npz')
    raw=np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv',delimiter='\t')
    train_ids=np.random.default_rng(401).permutation(protocol['forda_train'])
    val_ids=protocol['forda_validation']
    if config['qa']:
        train_ids=train_ids[:16];val_ids=val_ids[:16]
    assert not set(train_ids)&set(val_ids)
    np.savez(out/'split-indices.npz',train=train_ids,validation=val_ids)
    x=raw[:,1:,None].astype('float32');y=(raw[:,0]==1).astype('int32')
    assert np.isfinite(x).all()
    functions=[]
    for cell in json.loads((ROOT/'notebooks/01_forda_transformer.ipynb').read_text())['cells']:
        if cell['cell_type']=='code':
            functions.extend(n for n in ast.parse(''.join(cell['source'])).body
                if isinstance(n,ast.FunctionDef) and n.name in {'transformer_encoder','build_model'})
    namespace={'keras':keras,'layers':layers,'n_classes':2}
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_forda_architecture','exec'),namespace)
    model=namespace['build_model']((500,1),head_size=256,num_heads=4,ff_dim=4,
        num_transformer_blocks=4,mlp_units=[128],mlp_dropout=.4,dropout=.25)
    model.compile(optimizer=keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy')
    initial=[v.copy() for v in model.get_weights()]
    completed=0;loss_sum=0.;batch_times=[]
    training_start=time.monotonic()
    def save():
        temporary=out/'checkpoint-pending.keras'
        model.save(temporary)
        os.replace(temporary,out/'checkpoint.keras')
        atomic_json(out/'progress.json',{'examples_processed':completed,
            'optimizer_steps':int(model.optimizer.iterations.numpy()),'planned_epochs':1,
            'completed_epochs':int(completed==len(train_ids)),
            'train_loss_sum':loss_sum,'checkpoint_sha256':sha(out/'checkpoint.keras'),
            'stochastic_exact_resume_verified':False})
    for start in range(0,len(train_ids),8):
        if STOP: break
        ids=train_ids[start:start+8]
        model.reset_metrics()
        begin=time.monotonic();loss=float(model.train_on_batch(x[ids],y[ids]))
        batch_times.append(time.monotonic()-begin)
        assert np.isfinite(loss)
        completed+=len(ids);loss_sum+=loss*len(ids)
        if len(batch_times)%32==0:
            save()
            print(json.dumps({'training_examples':completed,'of':len(train_ids),'elapsed_seconds':time.monotonic()-training_start}),flush=True)
    train_seconds=time.monotonic()-training_start
    save()
    changed=any(not np.array_equal(a,b) for a,b in zip(initial,model.get_weights()))
    result={'status':'incomplete','qa':config['qa'],'purpose':'one_epoch_runtime_pilot_not_converged_baseline',
        'completed_epochs':int(completed==len(train_ids)),'examples_processed':completed,
        'train_count':len(train_ids),'validation_count':len(val_ids),'optimizer_steps':int(model.optimizer.iterations.numpy()),
        'training_seconds':train_seconds,'training_mse_note':'classification uses cross entropy, not MSE',
        'training_cross_entropy':loss_sum/completed if completed else None,
        'weights_changed':changed,'official_test_scored':False,'batch_size':8,'seed':401,
        'checkpoint_sha256':sha(out/'checkpoint.keras'),'stochastic_exact_resume_verified':False,
        'adaptations':['batch8 instead of upstream batch64','stratified TRAIN-only 2880/721 split instead of notebook validation_split',
                       'one epoch only; chronological source indices shuffled once with NumPy seed401','custom train_on_batch loop for resource control'],
        'versions':{'tensorflow':tf.__version__,'keras':keras.__version__,'numpy':np.__version__}}
    if STOP:
        atomic_json(out/'result.json',result);return
    check=x[val_ids[:8]]
    expected=model(check,training=False).numpy()
    reloaded=keras.models.load_model(out/'checkpoint.keras')
    actual=reloaded(check,training=False).numpy()
    np.testing.assert_allclose(expected,actual,rtol=0,atol=0)
    result['reload_predictions_match']=True
    result['reloaded_optimizer_steps']=int(reloaded.optimizer.iterations.numpy())
    assert result['reloaded_optimizer_steps']==result['optimizer_steps']
    del reloaded
    validation_start=time.monotonic();predictions=[]
    for start in range(0,len(val_ids),8):
        if STOP:
            atomic_json(out/'result.json',result);return
        predictions.append(model(x[val_ids[start:start+8]],training=False).numpy())
    probabilities=np.concatenate(predictions)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1),1,atol=1e-6)
    labels=y[val_ids];predicted=probabilities.argmax(axis=1)
    np.savez_compressed(out/'development-predictions.npz',original_train_row=val_ids,labels=labels,probabilities=probabilities)
    result.update(status='complete',development_accuracy=float(np.mean(labels==predicted)),
        development_cross_entropy=float(np.mean(-np.log(np.clip(probabilities[np.arange(len(labels)),labels],1e-7,1)))),
        validation_seconds=time.monotonic()-validation_start,
        development_confusion_matrix=[[int(np.sum((labels==a)&(predicted==b))) for b in (0,1)] for a in (0,1)],
        batch_seconds=batch_times)
    atomic_json(out/'result.json',result)
    print(json.dumps({k:result[k] for k in ('status','completed_epochs','optimizer_steps','training_seconds','validation_seconds','development_accuracy')}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--qa',action='store_true');p.add_argument('--worker',action='store_true');args=p.parse_args()
    out=args.output.resolve()
    if args.worker:
        worker(out);return
    if not out.is_relative_to(ROOT/'outputs'):p.error('Use a fresh project outputs directory')
    audit=json.loads((ROOT/'reports/data-audit.json').read_text())
    raw=next(r for r in audit['files'] if r['path']=='data/forda/FordA_TRAIN.tsv')
    assert sha(ROOT/raw['path'])==raw['sha256']
    receipt=json.loads((PROTOCOL/'e2e-receipt.json').read_text())
    assert receipt['passed'] and sha(PROTOCOL/'protocol-data.npz')==receipt['derivative_sha256']
    source=next(r for r in json.loads((ROOT/'notebooks/sources.json').read_text())['files'] if r['local']=='01_forda_transformer.ipynb')
    assert sha(ROOT/'notebooks'/source['local'])==source['prepared_sha256']
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'config.json',{'qa':args.qa,'seed':401,'batch_size':8,'epochs':1,
        'script_sha256':sha(__file__),'supervisor_sha256':sha(ROOT/'scripts/run_weather.py'),
        'raw_train_sha256':raw['sha256'],'notebook_sha256':source['prepared_sha256'],
        'protocol_sha256':receipt['derivative_sha256'],'official_test_scored':False})
    seconds=120 if args.qa else 900
    result=supervise([sys.executable,'-B',__file__,'--output',str(out),'--worker'],out,seconds,3000)
    print(json.dumps({'output':str(out),**result},indent=2))
    if result['status']!='complete':sys.exit(1)

if __name__=='__main__':main()
