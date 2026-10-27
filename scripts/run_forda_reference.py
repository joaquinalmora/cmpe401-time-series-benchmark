"""Bounded FCN reference and M replications, with verified checkpoint continuation."""
import argparse
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from run_forda_minirocket import ROOT,COURSE,FAMILY,RAW_SHA,PROTOCOL_SHA,real_data,family_used,sha,save
STOP=False


def request_stop(*args):
    global STOP
    STOP=True


def setup():
    os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1',KERAS_HOME=str(ROOT/'data/keras-cache'))
    import socket
    def offline(*args,**kwargs):raise RuntimeError('Network disabled')
    socket.socket.connect=offline
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).name=='FordA_TEST.tsv':raise PermissionError('Official FordA TEST stays closed')
    sys.addaudithook(audit)
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    return tf


def build(arm,seed,rate):
    import keras
    keras.utils.set_random_seed(seed)
    if arm in ('M','AP'):
        from forda_study_models import build_model
        model=build_model(arm,seed=seed)
    else:
        inputs=keras.layers.Input((500,1));x=inputs
        for i in range(3):
            x=keras.layers.Conv1D(64,3,padding='same',name=f'conv{i}')(x);x=keras.layers.BatchNormalization(name=f'bn{i}')(x);x=keras.layers.ReLU(name=f'relu{i}')(x)
        x=keras.layers.GlobalAveragePooling1D(name='time_average')(x);model=keras.Model(inputs,keras.layers.Dense(2,activation='softmax',name='class_probability')(x))
    model.compile(optimizer=keras.optimizers.Adam(rate),loss='sparse_categorical_crossentropy',run_eagerly=True);model.optimizer.build(model.trainable_variables)
    return model


def arrays(model):
    return {**{f'model_{i}':v.numpy() for i,v in enumerate(model.variables)},**{f'optimizer_{i}':v.numpy() for i,v in enumerate(model.optimizer.variables)}}


def restore(folder,snapshot):
    import keras,numpy as np
    assert sha(folder/snapshot['checkpoint_file'])==snapshot['checkpoint_sha256'] and sha(folder/snapshot['variables_file'])==snapshot['variables_sha256']
    model=keras.models.load_model(folder/snapshot['checkpoint_file']);values=np.load(folder/snapshot['variables_file'])
    assert len(values.files)==len(model.variables)+len(model.optimizer.variables)
    for prefix,variables in [('model',model.variables),('optimizer',model.optimizer.variables)]:
        for i,v in enumerate(variables):
            value=values[f'{prefix}_{i}'];assert tuple(v.shape)==value.shape
            if 'seed_generator' not in v.path:np.testing.assert_array_equal(v.numpy(),value)
            v.assign(value);np.testing.assert_array_equal(v.numpy(),value)
    return model


def snapshot(folder,model,state,best=False):
    import numpy as np
    token='checkpoint-'+uuid.uuid4().hex;checkpoint=folder/(token+'.keras');values=folder/(token+'.npz');model.save(checkpoint);np.savez_compressed(values,**arrays(model))
    receipt={'checkpoint_file':checkpoint.name,'checkpoint_sha256':sha(checkpoint),'variables_file':values.name,'variables_sha256':sha(values)}
    state.update(receipt,optimizer_steps=int(model.optimizer.iterations.numpy()),learning_rate=float(model.optimizer.learning_rate.numpy()))
    if best:state['best_snapshot']=receipt.copy()
    save(folder/'state.json',state)


def probability(model,x,ids,batch):
    import numpy as np
    return np.concatenate([model(x[ids[i:i+batch]],training=False).numpy() for i in range(0,len(ids),batch)])


def training_part(output,part,arm,resume,pause_steps,stop_at):
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop);setup()
    import keras,numpy as np
    if arm=='AP':import forda_study_models  # Register the serialized fixed-position layer before resume.
    cfg=json.loads((output/'config.json').read_text())
    for path,digest in cfg['source_sha256'].items():assert sha(path)==digest
    assert {k:metadata.version(k) for k in ['tensorflow','keras','numpy']}==cfg['versions']
    folder=output/part
    if cfg['qa']:
        rng=np.random.default_rng(7301);x=rng.normal(size=(48,500,1)).astype(np.float32);y=np.arange(48,dtype=np.int64)%2;train=np.arange(32);dev=np.arange(32,48)
        recipe={'batch':8,'epochs':6,'patience':5,'lr_patience':2 if arm=='FCN' else 0,'initial_lr':.001 if arm in ('FCN','AP') else .0001,'minimum_lr':.0001}
    else:
        raw,y,train,dev=real_data();x=raw.transpose(0,2,1);recipe=cfg['recipe']
    assert x.shape[1:]==(500,1) and not set(train)&set(dev)
    if resume:
        state=json.loads((folder/'state.json').read_text());assert state['status']=='paused';model=restore(folder,state);state['restoration_verified']=True
    else:
        folder.mkdir();model=build(arm,cfg['seed'],recipe['initial_lr']);state={'status':'running','epoch':0,'offset':0,'loss_sum':0.,'optimizer_steps':0,'wait':0,'lr_wait':0,'best_epoch':None,'best_loss':None,'best_snapshot':None,'history':[],'restoration_verified':False,'arm':arm,'seed':cfg['seed']};snapshot(folder,model,state)
    assert int(model.optimizer.iterations.numpy())==state['optimizer_steps']
    np.savez(folder/'split-indices.npz',train=train,development=dev)
    def pause(reason):
        state['status']='paused';snapshot(folder,model,state);save(folder/'pause-receipt.json',{'reason':reason,**{k:state[k] for k in ['epoch','offset','optimizer_steps','wait','lr_wait','learning_rate']}});save(folder/'result.json',{'status':'paused','reason':reason,'optimizer_steps':state['optimizer_steps'],'official_test_scored':False})
    session_steps=0
    while state['epoch']<recipe['epochs'] and state['wait']<recipe['patience']:
        epoch=state['epoch'];order=np.random.default_rng(cfg['seed']+epoch).permutation(train);rate_used=float(model.optimizer.learning_rate.numpy())
        while state['offset']<len(order):
            if STOP or time.time()>=stop_at:pause('signal' if STOP else 'session_window');return
            ids=order[state['offset']:state['offset']+recipe['batch']];model.reset_metrics();loss=float(model.train_on_batch(x[ids],y[ids]));assert np.isfinite(loss)
            state['offset']+=len(ids);state['loss_sum']+=loss*len(ids);session_steps+=1;state['optimizer_steps']=int(model.optimizer.iterations.numpy())
            if pause_steps and session_steps>=pause_steps:pause('synthetic_requested_mid_epoch_pause');return
            if session_steps%32==0:snapshot(folder,model,state)
        if STOP or time.time()>=stop_at:pause('signal_or_window_before_validation');return
        p=probability(model,x,dev,recipe['batch']);assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        ce=float(-np.log(np.clip(p[np.arange(len(dev)),y[dev]],1e-7,1)).mean());selected_loss=1+epoch*.1 if cfg['qa'] else ce
        improved=state['best_loss'] is None or selected_loss<state['best_loss']
        if improved:state.update(best_loss=selected_loss,best_epoch=epoch+1,wait=0,lr_wait=0)
        else:
            state['wait']+=1
            if recipe['lr_patience']:
                state['lr_wait']+=1
                if state['lr_wait']>=recipe['lr_patience']:
                    model.optimizer.learning_rate.assign(max(recipe['minimum_lr'],float(model.optimizer.learning_rate.numpy())*.5));state['lr_wait']=0
        row={'epoch':epoch+1,'training_cross_entropy':state['loss_sum']/len(train),'development_cross_entropy':ce,'development_accuracy':float((p.argmax(1)==y[dev]).mean()),'selection_loss':selected_loss,'learning_rate':rate_used,'next_learning_rate':float(model.optimizer.learning_rate.numpy())}
        state['history'].append(row);state.update(epoch=epoch+1,offset=0,loss_sum=0.,status='running');snapshot(folder,model,state,best=improved)
        print(json.dumps({'arm':arm,**row}),flush=True)
    state['status']='complete';snapshot(folder,model,state);np.savez_compressed(folder/'final-variables.npz',**arrays(model))
    selected=restore(folder,state['best_snapshot']);p=probability(selected,x,dev,recipe['batch']);np.savez_compressed(folder/'selected-predictions.npz',original_train_row=dev,labels=y[dev],probabilities=p)
    report={'status':'complete','arm':arm,'seed':cfg['seed'],'qa':cfg['qa'],'official_test_scored':False,'completed_epochs':state['epoch'],'optimizer_steps':state['optimizer_steps'],'early_stopped':state['wait']>=recipe['patience'],'best_epoch':state['best_epoch'],'development_accuracy':float((p.argmax(1)==y[dev]).mean()),'development_correct':int((p.argmax(1)==y[dev]).sum()),'development_count':len(dev),'development_cross_entropy':float(-np.log(np.clip(p[np.arange(len(dev)),y[dev]],1e-7,1)).mean()),'history':state['history'],'parameters':model.count_params(),'batchnorm_nontrainable_variables':sum('moving_' in v.path for v in model.non_trainable_variables),'dropout_generators':sum('seed_generator' in v.path for v in model.variables),'selected_snapshot':state['best_snapshot'],'checkpoint_restoration_verified':True,'resume_restoration_verified':state['restoration_verified'],'selected_predictions_sha256':sha(folder/'selected-predictions.npz')}
    save(folder/'result.json',report)


def timing_part(output,stop_at):
    started=time.perf_counter();setup()
    import keras,numpy as np,tensorflow as tf
    cfg=json.loads((output/'config.json').read_text());folder=output/'timing';folder.mkdir()
    for path,digest in cfg['source_sha256'].items():assert sha(path)==digest
    raw,y,train,dev=real_data();x=raw.transpose(0,2,1);model=build('FCN',401,.001);times=[]
    for i in range(37):
        if time.time()>=stop_at:save(folder/'result.json',{'status':'partial','reason':'session_window'});return
        ids=np.random.default_rng(1409+i).permutation(train)[:32];model.reset_metrics();t=time.perf_counter();loss=float(model.train_on_batch(x[ids],y[ids]));elapsed=time.perf_counter()-t;assert np.isfinite(loss)
        if i>=5:times.append(elapsed)
    t=time.perf_counter();model.save(folder/'pilot.keras');save_seconds=time.perf_counter()-t;np.savez(folder/'pilot-variables.npz',**arrays(model))
    restored=keras.models.load_model(folder/'pilot.keras');before=arrays(model);after=arrays(restored);assert before.keys()==after.keys()
    for k in before:np.testing.assert_array_equal(before[k],after[k])
    t=time.perf_counter();p=probability(restored,x,dev,32);inference_seconds=time.perf_counter()-t;assert p.shape==(721,2) and np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    np.savez_compressed(folder/'timing-predictions.npz',original_train_row=dev,probabilities=p)
    projection=100*(90*float(np.mean(times))+inference_seconds+4*save_seconds);gate=2*projection+90<=1200
    save(folder/'result.json',{'status':'complete','arm':'FCN','preflight_only':True,'training_batch_size':32,'warmup_updates':5,'timed_updates':32,'update_seconds':times,'mean_update_seconds':float(np.mean(times)),'development_forward_seconds':inference_seconds,'checkpoint_save_seconds':save_seconds,'projected100epochs_including_inference_and_checkpoint_seconds':projection,'conservative_seconds_2x_plus90':2*projection+90,'full_fit_1200_seconds_allowed':gate,'parameters':model.count_params(),'checkpoint_reload_verified':True,'optimizer_steps':int(model.optimizer.iterations.numpy()),'development_accuracy_computed':False,'official_test_scored':False,'wall_seconds':time.perf_counter()-started,'tf_intra_threads':tf.config.threading.get_intra_op_parallelism_threads(),'tf_inter_threads':tf.config.threading.get_inter_op_parallelism_threads()})


def worker(output,stop_at):
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop);cfg=json.loads((output/'config.json').read_text());assert family_used()==cfg['family_previous_seconds']
    for path,digest in cfg['source_sha256'].items():
        assert sha(path)==digest;dest=output/'code-snapshot'/Path(path).relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(Path(path).read_bytes())
    save(output/'source-snapshot.json',cfg['source_sha256'])
    def run(part,arm,resume=False,pause=0):
        if STOP:raise InterruptedError('Requested worker stop')
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--part',part,'--part-arm',arm,'--output',str(output),'--stop-at',str(stop_at),'--pause-steps',str(pause)]
        if resume:command.append('--resume')
        with (output/(part+('-continuation' if resume else '')+'.log')).open('w') as log:
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            while p.poll() is None:
                if STOP:p.terminate()
                time.sleep(.1)
            if p.wait()!=0:raise RuntimeError('Reference subprocess failed; preserve part logs')
        return json.loads((output/part/'result.json').read_text())
    if cfg['qa']:
        import numpy as np
        results={}
        for arm in ['M','FCN']:
            first=run(arm+'-uninterrupted',arm);paused=run(arm+'-resumed',arm,pause=18);assert paused['status']=='paused';second=run(arm+'-resumed',arm,resume=True)
            assert first['status']==second['status']=='complete'
            a=np.load(output/(arm+'-uninterrupted/final-variables.npz'));b=np.load(output/(arm+'-resumed/final-variables.npz'));assert a.files==b.files
            for key in a.files:np.testing.assert_allclose(a[key],b[key],atol=1e-6,rtol=1e-5)
            pa=np.load(output/(arm+'-uninterrupted/selected-predictions.npz'));pb=np.load(output/(arm+'-resumed/selected-predictions.npz'));np.testing.assert_allclose(pa['probabilities'],pb['probabilities'],atol=1e-6,rtol=1e-5);results[arm]=second
        save(output/'result.json',{'status':'complete','qa':True,'official_test_scored':False,'reference_resume_agreement':True,'arms':results});return
    if cfg['mode']=='preflight':
        r=run('timing','FCN');save(output/'result.json',{'status':r['status'],'qa':False,'mode':'preflight','official_test_scored':False,'timing':r});return
    r=run('fit',cfg['arm']);save(output/'result.json',{'status':r['status'],'qa':False,'mode':'fit','official_test_scored':False,'fit':r})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');p.add_argument('--preflight',action='store_true');p.add_argument('--arm',choices=['M','FCN'],default='FCN');p.add_argument('--seed',type=int,choices=[401,402,403],default=401);p.add_argument('--worker',action='store_true');p.add_argument('--part');p.add_argument('--part-arm',choices=['M','FCN']);p.add_argument('--resume',action='store_true');p.add_argument('--pause-steps',type=int,default=0);p.add_argument('--stop-at',type=float);args=p.parse_args();out=args.output.resolve()
    if args.part:
        if args.part=='timing':timing_part(out,args.stop_at)
        else:training_part(out,args.part,args.part_arm,args.resume,args.pause_steps,args.stop_at)
        return
    if args.worker:worker(out,args.stop_at);return
    assert not(args.qa and args.preflight)
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    plan=json.loads(FAMILY.read_text());assert plan['aggregate_seconds']==7200 and plan['seeds']==[401,402,403];used=family_used()
    recipe={'batch':8,'epochs':50,'patience':10,'lr_patience':0,'initial_lr':.0001,'minimum_lr':.0001} if args.arm=='M' else {'batch':32,'epochs':100,'patience':20,'lr_patience':10,'initial_lr':.001,'minimum_lr':.0001}
    versions={k:metadata.version(k) for k in ['tensorflow','keras','numpy']}
    if not args.qa and not args.preflight:
        if args.arm=='M':
            assert args.seed in [402,403],'Reuse the historical M seed401 result'
            historical=json.loads((ROOT/'outputs/forda-study-20261015/M/config.json').read_text());assert historical['bindings']['versions']==versions and historical['bindings']['model_builder_sha256']==sha(ROOT/'scripts/forda_study_models.py')
            assert historical['epochs']==50 and historical['patience']==10 and historical['batch_size']==8
        else:
            pre=ROOT/'outputs/forda-fcn-preflight-20261015';control=json.loads((pre/'control.json').read_text());r=json.loads((pre/'result.json').read_text());assert control['status']==r['status']=='complete' and r['timing']['full_fit_1200_seconds_allowed']
            previous=json.loads((pre/'config.json').read_text());assert previous['source_sha256'][str(Path(__file__).resolve())]==sha(Path(__file__).resolve()) and previous['versions']==versions
    cap=300 if args.qa or args.preflight else 600 if args.arm=='M' else 1200;window=min(cap,plan['aggregate_seconds']-used);assert window>30
    sources=[Path(__file__).resolve(),ROOT/'scripts/run_forda_minirocket.py',ROOT/'scripts/forda_study_models.py',ROOT/'docs/forda-reference-training.md',FAMILY,COURSE/'RESEARCH-BASELINES-2026-10-15.md',COURSE/'research_stage.py',ROOT/'scripts/run_forda_study_queue.py',ROOT/'scripts/run_weather.py']
    cfg={'worker_script':str(Path(__file__).resolve()),'qa':args.qa,'mode':'qa' if args.qa else 'preflight' if args.preflight else 'fit','arm':args.arm,'seed':args.seed,'recipe':recipe,'source_sha256':{str(path):sha(path) for path in sources},'versions':versions,'experiment_family':'forda-baselines-20261015','family_previous_seconds':used,'raw_train_sha256':RAW_SHA,'split_sha256':PROTOCOL_SHA,'qa_trace':'synthetic monotonically worsening selection-loss trace only in QA; real model updates/forward passes, nonzero scheduler/stop/cursor state at step18','official_test_scored':False}
    try:r=run_stage(out,cfg,window,ROOT/'.venv/bin/python')
    except (ValueError,RuntimeError) as error:p.error(str(error))
    print(json.dumps(r,indent=2))
    if r['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
