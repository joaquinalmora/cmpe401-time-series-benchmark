"""Eight-example CPU train/save/reload check of each supplied architecture."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ['KERAS_BACKEND']='tensorflow'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['KERAS_HOME']=str(ROOT/'data/keras-cache')
os.environ['MPLCONFIGDIR']=str(ROOT/'outputs/matplotlib-cache')

def fit_check(name,model,x,y,v,w,output,provenance):
    import numpy as np
    import keras
    start=time.perf_counter()
    initial=[a.copy() for a in model.get_weights()]
    history=model.fit(x,y,epochs=1,batch_size=2,shuffle=False,verbose=0)
    prediction=np.asarray(model(v,training=False))
    after=model.get_weights()
    changed=any(not np.array_equal(a,b) for a,b in zip(initial,after))
    loss=float(history.history['loss'][-1])
    assert np.isfinite(loss) and np.isfinite(prediction).all() and changed
    target=output/f'{name}.keras'
    model.save(target)
    reloaded=keras.models.load_model(target)
    restored=np.asarray(reloaded(v,training=False))
    np.testing.assert_allclose(prediction,restored,rtol=1e-5,atol=1e-6)
    np.savez(output/f'{name}-predictions.npz',inputs=v,targets=w,predictions=prediction,reloaded=restored)
    result={'epochs':1,'train_examples':len(x),'eval_examples':len(v),'input_shape':list(x.shape[1:]),
            'optimizer_steps':int(model.optimizer.iterations.numpy()),'weights_changed':changed,'finite_loss':True,
            'finite_predictions':True,'reload_matches':True,'reload_max_abs_error':float(np.max(np.abs(prediction-restored))),
            'train_eval_disjoint':True,'parameters':model.count_params(),'training_loss':loss,
            'elapsed_seconds':time.perf_counter()-start,'model_path':target.name,'prediction_path':f'{name}-predictions.npz',
            'model_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'provenance':provenance}
    del reloaded
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve()
    if output.exists(): raise FileExistsError('Use a new output folder to preserve earlier evidence')
    if not output.is_relative_to(ROOT/'outputs'): raise ValueError('Output must be inside project outputs')
    output.mkdir(parents=True)
    total_start=time.perf_counter()
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    from keras import layers
    import numpy as np
    import pandas as pd
    keras.utils.set_random_seed(401)
    data_audit=json.loads((ROOT/'reports/data-audit.json').read_text())
    raw=np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv',delimiter='\t')
    rng=np.random.default_rng(401)
    selected=[rng.permutation(np.flatnonzero(raw[:,0]==label))[:6] for label in [-1,1]]
    train=np.concatenate([row[:4] for row in selected]);valid=np.concatenate([row[4:] for row in selected])
    assert not set(train)&set(valid)
    x=raw[train,1:,None].astype('float32');v=raw[valid,1:,None].astype('float32')
    y=(raw[train,0]==1).astype('int32');w=(raw[valid,0]==1).astype('int32')
    notebook=ROOT/'notebooks/01_forda_transformer.ipynb'
    notebook_sources=json.loads((ROOT/'notebooks/sources.json').read_text())
    expected=next(row['prepared_sha256'] for row in notebook_sources['files'] if row['local']==notebook.name)
    if hashlib.sha256(notebook.read_bytes()).hexdigest()!=expected:
        raise ValueError('Pinned architecture notebook changed; inspect and update provenance before running')
    nb=json.loads(notebook.read_text())
    functions=[]
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            tree=ast.parse(''.join(cell['source']))
            functions.extend(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'transformer_encoder','build_model'})
    assert {f.name for f in functions}=={'transformer_encoder','build_model'}
    namespace={'keras':keras,'layers':layers,'n_classes':2}
    # Execute only the two inspected, pinned upstream architecture definitions, not notebook training cells.
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_keras_architecture','exec'),namespace)
    model=namespace['build_model']((500,1),head_size=256,num_heads=4,ff_dim=4,num_transformer_blocks=4,mlp_units=[128],mlp_dropout=.4,dropout=.25)
    model.compile(loss='sparse_categorical_crossentropy',optimizer=keras.optimizers.Adam(learning_rate=1e-4))
    models={}
    models['forda_transformer']=fit_check('forda_transformer',model,x,y,v,w,output,{'train_rows':train.tolist(),'eval_rows':valid.tolist(),'both_from_official_training_split':True,'architecture':'Original pinned Keras model; only examples/epochs/batch reduced','seed':401})
    del model
    keras.backend.clear_session()
    keras.utils.set_random_seed(401)
    frame=pd.read_csv(ROOT/'data/jena/jena_climate_2009_2016.csv')
    columns=data_audit['jena']['selected_features'];features=frame[columns].to_numpy(dtype='float64')
    boundary=data_audit['jena']['training_boundary_row']
    mean=features[:boundary].mean(axis=0);std=features[:boundary].std(axis=0)
    assert (std>0).all()
    scaled=((features-mean)/std).astype('float32')
    train_start=np.arange(8);valid_start=boundary+np.arange(4)
    offsets=np.arange(0,720,6);target_offset=792
    assert train_start.max()+target_offset < boundary <= valid_start.min()
    x=scaled[train_start[:,None]+offsets];v=scaled[valid_start[:,None]+offsets]
    y=scaled[train_start+target_offset,1:2];w=scaled[valid_start+target_offset,1:2]
    assert all(np.isfinite(a).all() for a in [x,v,y,w])
    inputs=keras.Input(shape=(120,7));hidden=layers.LSTM(32)(inputs);model=keras.Model(inputs,layers.Dense(1)(hidden))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),loss='mse')
    models['weather_lstm']=fit_check('weather_lstm',model,x,y,v,w,output,{'train_window_starts':train_start.tolist(),'eval_window_starts':valid_start.tolist(),'normalization_end_exclusive':boundary,'feature_names':columns,'sampling_step':6,'input_row_offsets':offsets.tolist(),'target_row_offset':target_offset,'architecture':'Original 32-unit LSTM and Dense(1); only examples/epochs/batch reduced','seed':401})
    np.savez(output/'weather-normalization.npz',mean=mean,std=std)
    report={'purpose':'pipeline_feasibility_not_model_quality','device':'CPU','cpu_threads':2,'official_test_scored':False,
            'versions':{'python':__import__('sys').version.split()[0],'keras':keras.__version__,'tensorflow':tf.__version__,'numpy':np.__version__},
            'data_sha256':{row['path']:row['sha256'] for row in data_audit['files']},'models':models,
            'total_seconds_including_imports':time.perf_counter()-total_start,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'rss_platform':'macOS reports ru_maxrss in bytes','gpu_devices_visible':str(tf.config.get_visible_devices('GPU')),
            'limitations':['Eight training and four evaluation examples per model, one epoch; no accuracy claim.','Weather smoke preserves original notebook indexing. Target offset 792 versus last input offset 714 is 78 raw steps; audit forecast horizon before full experiments.','Raw weather sentinels and timestamp anomalies remain as recorded in data audit; no silent cleaning.','Epoch timing excludes installation/downloads.']}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'models':{k:{key:row[key] for key in ['parameters','elapsed_seconds','reload_matches']} for k,row in models.items()},'peak_process_rss_bytes':report['peak_process_rss_bytes'],'output':str(output)},indent=2))

if __name__=='__main__':main()
