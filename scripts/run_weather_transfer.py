"""One supervised frozen 2025 transfer assessment; historical results stay closed."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import signal
import sys
import time
os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1')
import numpy as np
ROOT=Path(__file__).resolve().parents[1];COURSE=ROOT.parent
DATA=ROOT/'outputs/weather-transfer-2025-plan-20261015';PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z'
LAGS=np.array([0,1,2,3,6,12,24,48,71]);ALPHAS=[1,10,100,1000];HOUR=3600*10**9;STOP=False


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def verify(mapping):
    for p,expected in mapping.items():assert sha(p)==expected,str(p)


def source_map():
    frozen=json.loads((DATA/'data-freeze.json').read_text());files=[Path(__file__).resolve(),ROOT/'scripts/report_weather_transfer.py',ROOT/'tests/e2e_weather_transfer.py',ROOT/'tests/e2e_weather_transfer_report.py',ROOT/'docs/weather-2025-transfer-execution.md',DATA/'data-freeze.json',DATA/'prepared-data.npz',COURSE/'research_stage.py']+[Path(p) for p in frozen['source_sha256']]
    for model in frozen['models']:files.extend([Path(model['checkpoint']),Path(model['config'])])
    verify(frozen['source_sha256']);assert sha(DATA/'prepared-data.npz')==frozen['prepared_sha256']
    for model in frozen['models']:
        assert sha(model['checkpoint'])==model['checkpoint_sha256'] and sha(model['config'])==model['config_sha256']
    return {str(p):sha(p) for p in files}


def design(features,anchors):return features[anchors[:,None]-LAGS].reshape(len(anchors),-1).astype(np.float64)


def ridge_fit(x,y,alpha):
    xm=x.mean(0);ym=float(y.mean());xc=x-xm;coef=np.linalg.solve(xc.T@xc+alpha*np.eye(x.shape[1]),xc.T@(y-ym));return coef,float(ym-xm@coef)


def reserve_claim(path,record):
    with path.open('x') as stream:stream.write(json.dumps(record,indent=2)+'\n')


def calendar_bootstrap(times,difference,replicates=2000,seed=419,days=14):
    times=np.asarray(times,dtype=np.int64);difference=np.asarray(difference,dtype=float);assert len(times)==len(difference) and np.all(np.diff(times)>0)
    grid=np.arange(times[0],times[-1]+HOUR,HOUR,dtype=np.int64);positions=(times-times[0])//HOUR;assert np.array_equal(grid[positions],times)
    values=np.full(len(grid),np.nan);values[positions]=difference;length=days*24;assert len(grid)>=length
    rng=np.random.default_rng(seed);offset=np.arange(length);blocks=int(np.ceil(len(grid)/length));boot=np.empty(replicates)
    for i in range(replicates):
        starts=rng.integers(0,len(grid)-length+1,size=blocks);sample=(starts[:,None]+offset).ravel()[:len(grid)];boot[i]=np.nanmean(values[sample])
    assert np.isfinite(boot).all()
    return {'paired_mean':float(difference.mean()),'interval95':np.quantile(boot,[.025,.975]).tolist(),'replicates':replicates,'seed':seed,'calendar_block_days':days,'hourly_grid_count':len(grid),'paired_observed_count':len(times),'missing_calendar_hours':len(grid)-len(times),'method':'noncircular moving calendar blocks on full hourly grid; missing pairs retained as NaN; truncate concatenation to original elapsed grid length'}


def keras_runtime():
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    return keras


def qa(output):
    try:(DATA/'prepared-data.npz').open('rb')
    except PermissionError:pass
    else:raise AssertionError('QA could read new-period observations')
    rng=np.random.default_rng(7);x=rng.normal(size=(100,63))+4.;y=x@rng.normal(size=63)+17.
    coef,intercept=ridge_fit(x,y,10);aug=np.column_stack([x,np.ones(len(x))]);penalty=np.column_stack([np.sqrt(10)*np.eye(63),np.zeros(63)]);expected=np.linalg.lstsq(np.vstack([aug,penalty]),np.r_[y,np.zeros(63)],rcond=None)[0]
    np.testing.assert_allclose(np.r_[coef,intercept],expected,atol=1e-10);np.testing.assert_allclose((x@coef+intercept).mean(),y.mean(),atol=1e-12)
    features=np.arange(300*7,dtype=float).reshape(300,7);anchors=np.array([167,200]);np.testing.assert_array_equal(design(features,anchors),features[anchors[:,None]-LAGS].reshape(2,63));assert features[anchors-12,1].tolist()==[1086.,1317.]
    times=np.arange(1000,dtype=np.int64)*HOUR;keep=np.arange(1000)!=500;b=calendar_bootstrap(times[keep],np.ones(999),replicates=50);assert b['interval95']==[1.,1.] and b['missing_calendar_hours']==1 and b['hourly_grid_count']==1000
    claim=output/'synthetic.claim';reserve_claim(claim,{'qa':True})
    try:reserve_claim(claim,{'qa':False})
    except FileExistsError:pass
    else:raise AssertionError('Repeat claim allowed')
    changed=output/'changed.txt';changed.write_text('before');frozen={str(changed):sha(changed)};changed.write_text('after')
    try:verify(frozen)
    except AssertionError:pass
    else:raise AssertionError('Changed source accepted')
    from unittest.mock import patch
    boundary=output/'frozen-boundary';boundary.mkdir();p=boundary/'historical.txt';p.write_text('frozen');original=sha(p);p.write_text('changed');(boundary/'prepared-data.npz').write_bytes(b'QA only')
    write(boundary/'data-freeze.json',{'source_sha256':{str(p):original},'prepared_sha256':sha(boundary/'prepared-data.npz'),'models':[]})
    with patch.dict(globals(),{'DATA':boundary}):
        try:source_map()
        except AssertionError:pass
        else:raise AssertionError('Frozen historical bytes silently rebound')
    keras=keras_runtime();data=json.loads((DATA/'data-freeze.json').read_text());saved={}
    for info in data['models']:
        assert sha(info['checkpoint'])==info['checkpoint_sha256'];model=keras.models.load_model(info['checkpoint'],compile=False);inputs=rng.normal(size=(5,info['context'],7)).astype(np.float32)
        a=model(inputs,training=False).numpy().reshape(-1);b=np.concatenate([model(inputs[i:i+2],training=False).numpy().reshape(-1) for i in range(0,5,2)]);np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6);saved[info['variant']]=a;del model;keras.backend.clear_session()
    np.savez_compressed(output/'synthetic-predictions.npz',**saved)
    with np.load(output/'synthetic-predictions.npz') as d:
        for k,v in saved.items():np.testing.assert_array_equal(v,d[k])
    write(output/'result.json',{'status':'complete','qa':True,'ridge_matches_augmented_lstsq':True,'ridge_intercept_unpenalized':True,'ridge_no_assessment_access':True,'lags_and_seasonal_verified':True,'calendar_blocks_preserve_gaps':True,'frozen_models_batch_agreement':True,'checkpoint_hashes_verified':True,'claim_duplicate_rejected':True,'cached_predictions_reload':True,'source_change_rejected':True,'new_period_predictions':0})


def ridge(output):
    # Only TRAIN/development keys are read; no new-period array or old final IDs.
    with np.load(PROTOCOL/'protocol-data.npz') as d:
        features=((d['weather_features']-d['mean'])/d['std']).astype(np.float32);train=d['weather_train'];dev=d['weather_validation'];scale=float(d['std'][1]);times=d['time_ns']
    assert np.all(times[train+12]<np.datetime64('2014-01-01','ns').astype(np.int64))
    assert np.all((times[dev+12]>=np.datetime64('2014-01-01','ns').astype(np.int64))&(times[dev+12]<np.datetime64('2015-01-01','ns').astype(np.int64)))
    x=design(features,train);v=design(features,dev);y=features[train+12,1].astype(float);truth=features[dev+12,1].astype(float);assert np.isfinite(x).all() and np.isfinite(v).all()
    records=[];best=None
    for alpha in ALPHAS:
        if STOP:raise InterruptedError('Stop during ridge preparation')
        coef,intercept=ridge_fit(x,y,alpha);error=float(np.mean(np.abs(v@coef+intercept-truth))*scale);records.append({'alpha':alpha,'development_mae_celsius':error})
        if best is None or error<best[0]:best=(error,alpha,coef,intercept)
    error,alpha,coef,intercept=best;np.savez_compressed(output/'ridge.npz',coef=coef,intercept=intercept,lags=LAGS)
    write(output/'result.json',{'status':'complete','qa':False,'stage':'ridge','train_count':len(train),'development_count':len(dev),'selection':records,'selected_alpha':alpha,'selected_development_mae_celsius':error,'ridge_sha256':sha(output/'ridge.npz'),'new_period_predictions':0,'old_final_predictions':0,'train_target_sha256':hashlib.sha256(times[train+12].tobytes()).hexdigest(),'development_target_sha256':hashlib.sha256(times[dev+12].tobytes()).hexdigest(),'fit':'centered ridge, unpenalized intercept; normalized63input features and normalizedtemperaturetarget'})


def assess(output,stop_at):
    cfg=json.loads((output/'config.json').read_text());freeze_path=Path(cfg['assessment_freeze']);assert sha(freeze_path)==cfg['assessment_freeze_sha256'];frozen=json.loads(freeze_path.read_text());verify(frozen['source_sha256']);assert sha(frozen['ridge'])==frozen['ridge_sha256']
    reserve_claim(ROOT/'outputs/weather-transfer-2025.claim',{'output':str(output),'config_sha256':sha(output/'config.json'),'assessment_freeze_sha256':sha(freeze_path),'time':datetime.now().astimezone().isoformat(),'scope':'one-time2025assessment; no automatic retry or retuning'})
    data_freeze=json.loads((DATA/'data-freeze.json').read_text());assert sha(DATA/'prepared-data.npz')==data_freeze['prepared_sha256']
    with np.load(DATA/'prepared-data.npz') as d:features=d['features'];raw=d['weather_features'];anchors=d['anchors'];times=d['target_time_ns'];truth=d['target_temperature'];mean=d['mean'];std=d['std']
    np.savez_compressed(output/'targets.npz',target_time_ns=times,truth=truth)
    files={};chunks=output/'prediction-chunks';chunks.mkdir()
    def save(name,pred):
        assert np.shape(pred)==np.shape(truth) and np.isfinite(pred).all();p=output/('predictions-'+name+'.npz');np.savez_compressed(p,prediction=pred,target_time_ns=times);files[name]={'path':str(p),'sha256':sha(p),'count':len(pred)};write(output/'prediction-state.json',{'completed_models':files,'target_sha256':sha(output/'targets.npz'),'no_resume':True})
    save('persistence',raw[anchors,1]);save('daily_seasonal',raw[anchors-12,1])
    with np.load(frozen['ridge']) as d:coef=d['coef'];intercept=float(d['intercept']);np.testing.assert_array_equal(d['lags'],LAGS)
    save('ridge',(design(features,anchors)@coef+intercept)*std[1]+mean[1]);keras=keras_runtime()
    for info in data_freeze['models']:
        assert sha(info['checkpoint'])==info['checkpoint_sha256'];model=keras.models.load_model(info['checkpoint'],compile=False);pred=[];offsets=np.arange(-info['context']+1,1)
        for start in range(0,len(anchors),128):
            if STOP or time.time()>=stop_at:raise InterruptedError('Stop during frozen inference; retain claim and committed predictions')
            ids=anchors[start:start+128];inputs=features[ids[:,None]+offsets];assert np.isfinite(inputs).all();values=model(inputs,training=False).numpy().reshape(-1)*std[1]+mean[1];pred.extend(values.tolist());np.savez_compressed(chunks/(info['variant']+'-'+str(start)+'.npz'),prediction=values,target_time_ns=times[start:start+len(ids)]);write(output/'batch-progress.json',{'variant':info['variant'],'completed':start+len(ids),'planned':len(anchors),'at':time.time()})
        save(info['variant'],np.asarray(pred));del model;keras.backend.clear_session()
    write(output/'result.json',{'status':'complete','qa':False,'stage':'assess','count':len(truth),'prediction_files':files,'targets_sha256':sha(output/'targets.npz'),'assessment_freeze_sha256':sha(freeze_path),'historical_final_reopened':False,'new_period_retuning':False})


def worker(output,stop_at):
    def stop(*args):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);cfg=json.loads((output/'config.json').read_text());verify(cfg['source_sha256'])
    for name in cfg['source_sha256']:
        p=Path(name)
        if p.suffix in ['.py','.md']:
            dest=output/'code-snapshot'/p.relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    assert {k:metadata.version(k) for k in cfg['versions']}==cfg['versions']
    if cfg['stage'] in ['qa','ridge']:
        def audit(event,args):
            if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
                p=Path(os.fsdecode(args[0])).absolute()
                if p==DATA/'prepared-data.npz' or p.is_relative_to(ROOT/'data/weather-transfer-2025-20261015') or '2026' in p.name and p.suffix=='.csv':raise PermissionError('QA/ridge cannot read assessment observations')
        sys.addaudithook(audit)
    if cfg['stage']=='qa':qa(output)
    elif cfg['stage']=='ridge':ridge(output)
    else:assess(output,stop_at)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['qa','ridge','freeze','assess']);p.add_argument('--output',type=Path,required=True);p.add_argument('--ridge',type=Path);p.add_argument('--freeze-path',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--stop-at',type=float);args=p.parse_args();out=args.output.resolve()
    if args.worker:worker(out,args.stop_at);return
    sources=source_map();verify(sources)
    qas=sorted((ROOT/'outputs').glob('weather-transfer-qa-*/e2e-receipt.json'))
    if args.stage!='qa':
        assert qas and json.loads(qas[-1].read_text())['passed'];verified=json.loads((qas[-1].parent/'config.json').read_text());assert verified['source_sha256']==sources and verified['versions']=={k:metadata.version(k) for k in verified['versions']}
    if args.stage=='freeze':
        assert args.ridge and not out.exists();r=args.ridge.resolve();result=json.loads((r/'result.json').read_text());assert result['stage']=='ridge' and result['status']=='complete' and json.loads((r/'control.json').read_text())['status']=='complete';assert json.loads((r/'config.json').read_text())['source_sha256']==sources
        assert sha(r/'ridge.npz')==result['ridge_sha256'];assert json.loads((r/'control.json').read_text())['config_sha256']==sha(r/'config.json');out.mkdir(parents=True);write(out/'assessment-freeze.json',{'source_sha256':sources,'data_freeze_sha256':sha(DATA/'data-freeze.json'),'ridge':str(r/'ridge.npz'),'ridge_sha256':sha(r/'ridge.npz'),'ridge_result_sha256':sha(r/'result.json'),'ridge_result':str(r/'result.json'),'qa_receipt_sha256':sha(qas[-1]),'selected_alpha':result['selected_alpha'],'primary':'C1 minus ridge mean absolute error, degreesCelsius','bootstrap':{'replicates':2000,'seed':419,'calendar_block_days':14},'before_new_period_prediction':True,'versions':verified['versions']});print(out/'assessment-freeze.json');return
    cfg={'worker_script':str(Path(__file__).resolve()),'qa':args.stage=='qa','stage':args.stage,'source_sha256':sources,'experiment_family':'weather-transfer-2025-20261015','versions':{k:metadata.version(k) for k in ['numpy','pandas','tensorflow','keras']}}
    if args.stage=='assess':
        assert args.freeze_path;fp=args.freeze_path.resolve();f=json.loads(fp.read_text());assert f['source_sha256']==sources and f['versions']==cfg['versions'] and not (ROOT/'outputs/weather-transfer-2025.claim').exists();cfg.update(assessment_freeze=str(fp),assessment_freeze_sha256=sha(fp))
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    from zoneinfo import ZoneInfo
    cutoff=datetime(2026,10,16,8,45,tzinfo=ZoneInfo('America/Vancouver')).timestamp();window=min(120 if args.stage=='qa' else 300,cutoff-time.time());assert window>30
    c=run_stage(out,cfg,window,ROOT/'.venv/bin/python');print(json.dumps(c))
    if c['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
