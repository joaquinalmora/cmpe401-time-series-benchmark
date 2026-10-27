"""Phase2 AP trainability diagnostic: fixed32 TRAIN rows, no development/TEST scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from research_stage import run_stage
from run_weather import atomic_json,sha
from run_forda_study import bindings,PROTOCOL
STOP=False


def worker(output,stop_at):
    global STOP
    def stop(*args):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    import numpy as np
    from forda_study_models import build_model
    config=json.loads((output/'config.json').read_text())
    for path,expected in config['source_sha256'].items():assert sha(path)==expected
    assert bindings()==config['data_bindings']
    data=np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv',delimiter='\t')
    labels=(data[:,0]==1).astype('int32');protocol=np.load(PROTOCOL/'protocol-data.npz');train=protocol['forda_train']
    rng=np.random.default_rng(1401)
    ids=rng.permutation(np.concatenate([rng.choice(train[labels[train]==c],16,replace=False) for c in [0,1]]))
    assert len(set(ids))==32 and not set(ids)&set(protocol['forda_validation'])
    x=data[ids,1:,None].astype('float32');y=labels[ids];assert np.isfinite(x).all()
    np.savez(output/'subset.npz',original_train_row=ids,labels=y)
    cells=[]
    for learning_rate in [1e-4,1e-3]:
        for dropout in ['on','off']:
            if STOP or time.time()>=stop_at:
                atomic_json(output/'result.json',{'status':'paused','reason':'signal' if STOP else 'session_window','qa':config['qa'],'official_test_scored':False,'diagnostic_only':True,'cells':cells});return
            keras.backend.clear_session()
            base=build_model('AP',seed=401)
            if dropout=='off':
                def clone(layer):
                    cfg=layer.get_config()
                    if isinstance(layer,keras.layers.Dropout):cfg['rate']=0.
                    if isinstance(layer,keras.layers.MultiHeadAttention):cfg['dropout']=0.
                    return layer.__class__.from_config(cfg)
                model=keras.models.clone_model(base,clone_function=clone)
                for before,after in zip(base.trainable_weights,model.trainable_weights,strict=True):
                    assert before.shape==after.shape;after.assign(before)
            else:model=base
            initial=[v.numpy().copy() for v in model.trainable_weights]
            initial_hash=hashlib.sha256(b''.join(v.tobytes() for v in initial)).hexdigest()
            effective={layer.name:float(layer.get_config()['rate' if isinstance(layer,keras.layers.Dropout) else 'dropout']) for layer in model.layers if isinstance(layer,(keras.layers.Dropout,keras.layers.MultiHeadAttention))}
            if dropout=='off':assert all(rate==0 for rate in effective.values())
            else:assert any(rate>0 for rate in effective.values())
            model.compile(optimizer=keras.optimizers.Adam(learning_rate),loss='sparse_categorical_crossentropy',run_eagerly=True)
            name=f'lr{learning_rate:g}-dropout-{dropout}';folder=output/name;folder.mkdir()
            cell={'name':name,'learning_rate':learning_rate,'dropout':dropout,'effective_dropout':effective,'initial_trainable_sha256':initial_hash,'parameters':model.count_params(),'subset_count':32,'history':[]}
            atomic_json(folder/'recipe.json',{**cell,'max_updates':config['max_updates'],'gate_training_accuracy':.95})
            def evaluate(step):
                p=np.concatenate([model(x[start:start+8],training=False).numpy() for start in range(0,32,8)])
                assert p.shape==(32,2) and np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
                row={'update':step,'training_accuracy':float(np.mean(p.argmax(1)==y)),'training_cross_entropy':float(-np.log(np.clip(p[np.arange(32),y],1e-7,1)).mean())}
                cell['history'].append(row);atomic_json(folder/'progress.json',row);print(json.dumps({'cell':name,**row}),flush=True);return p
            probability=evaluate(0);paused=False;order=None
            for step in range(1,config['max_updates']+1):
                if STOP or time.time()>=stop_at:paused=True;break
                cursor=(step-1)%4
                if cursor==0:order=np.random.default_rng(2401+(step-1)//4).permutation(32)
                batch=order[cursor*8:(cursor+1)*8];model.reset_metrics();loss=float(model.train_on_batch(x[batch],y[batch]));assert np.isfinite(loss)
                if step%config['evaluate_every']==0 or step==config['max_updates']:
                    probability=evaluate(step)
                    if not config['qa'] and cell['history'][-1]['training_accuracy']>=.95:break
            steps=int(model.optimizer.iterations.numpy())
            if cell['history'][-1]['update']!=steps:probability=evaluate(steps)
            model.save(folder/'model.keras');reloaded=keras.models.load_model(folder/'model.keras',compile=False)
            restored=np.concatenate([reloaded(x[start:start+8],training=False).numpy() for start in range(0,32,8)])
            difference=float(np.max(np.abs(restored-probability)));np.testing.assert_allclose(restored,probability,atol=1e-6,rtol=1e-5)
            np.savez_compressed(folder/'training-predictions.npz',original_train_row=ids,labels=y,probabilities=probability)
            cell.update(status='paused' if paused else 'complete',optimizer_steps=steps,weights_changed=any(not np.array_equal(a,v.numpy()) for a,v in zip(initial,model.trainable_weights,strict=True)),checkpoint_reload_verified=True,maximum_checkpoint_probability_difference=difference,training_accuracy=cell['history'][-1]['training_accuracy'],training_cross_entropy=cell['history'][-1]['training_cross_entropy'],gate_passed=cell['history'][-1]['training_accuracy']>=.95,checkpoint_sha256=sha(folder/'model.keras'),predictions_sha256=sha(folder/'training-predictions.npz'))
            assert cell['weights_changed'] or steps==0
            atomic_json(folder/'result.json',cell);cells.append(cell)
            atomic_json(output/'progress.json',{'completed_cells':sum(c['status']=='complete' for c in cells),'active_cell':name,'optimizer_steps':steps,'gate_passed':cell['gate_passed']})
            if paused:
                atomic_json(output/'result.json',{'status':'paused','reason':'signal' if STOP else 'session_window','qa':config['qa'],'official_test_scored':False,'diagnostic_only':True,'cells':cells});return
    assert len({c['initial_trainable_sha256'] for c in cells})==1
    atomic_json(output/'result.json',{'status':'complete','qa':config['qa'],'official_test_scored':False,'development_scored':False,'diagnostic_only':True,'cells':cells,'meaning':'Can this recipe fit32fixedTRAINexamples? No generalization or SOTA inference.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--qa',action='store_true');parser.add_argument('--worker',action='store_true');parser.add_argument('--stop-at',type=float)
    args=parser.parse_args();output=args.output.resolve()
    if args.worker:worker(output,args.stop_at);return
    sources=[Path(__file__),ROOT/'scripts/forda_study_models.py',ROOT.parent/'research_stage.py',ROOT/'scripts/run_forda_study.py',ROOT/'scripts/run_forda_study_queue.py',ROOT/'scripts/run_weather.py']
    recipe={'worker_script':str(Path(__file__).resolve()),'qa':args.qa,'max_updates':2 if args.qa else 1000,'evaluate_every':1 if args.qa else 25,'learning_rates':[.0001,.001],'dropout':['on','off'],'subset_seed':1401,'subset_count':32,'batch_size':8,'model_seed':401,'gate_training_accuracy':.95,'data_bindings':bindings(),'source_sha256':{str(p):sha(p) for p in sources},'purpose':'Training-only AP optimization diagnostic, original final results preserved'}
    try:control=run_stage(output,recipe,240 if args.qa else 900,ROOT/'.venv/bin/python')
    except (ValueError,RuntimeError) as error:parser.error(str(error))
    print(json.dumps(control,indent=2))
    if control['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
