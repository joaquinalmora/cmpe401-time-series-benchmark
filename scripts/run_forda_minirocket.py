"""Bounded, isolated MiniRocket reference. Official FordA TEST is never read."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];COURSE=ROOT.parent
PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z/protocol-data.npz'
RAW=ROOT/'data/forda/FordA_TRAIN.tsv'
RAW_SHA='f80f6df3336194b2d52bb29fc41c980e7f0a809c80a5c5b79121d74622e0a7de'
PROTOCOL_SHA='b842b7d8eb51f40b8f1d16e3fae98d2bb54469e124350ff1c8ad059587e54fda'
PYTHON=ROOT/'.venv-minirocket/bin/python'
FAMILY=ROOT/'outputs/forda-baselines-20261015/plan.json'
CACHE=ROOT/'outputs/minirocket-numba-cache-20261015'
STOP=False
PACKAGES=['sktime','numba','llvmlite','numpy','scikit-learn','scipy','threadpoolctl','joblib','pandas']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def family_used():
    ledger=json.loads((COURSE/'outputs/phase2-pilots-20261015/state.json').read_text());used=0.
    for row in ledger['stage_receipts']:
        cfg=json.loads((Path(row['output'])/'config.json').read_text())
        if cfg.get('experiment_family')=='forda-baselines-20261015':used+=row['wall_seconds']
    return used


def request_stop(*args):
    global STOP
    STOP=True


def synthetic():
    import numpy as np
    rng=np.random.default_rng(7001);labels=np.arange(64)%2;t=np.arange(500,dtype=np.float32)/500
    x=np.array([np.sin(2*np.pi*(3 if y==0 else 19)*t+rng.uniform(0,6.28))+.02*rng.normal(size=500) for y in labels],dtype=np.float32)[:,None,:]
    return x[:48],labels[:48],x[48:],labels[48:]


def real_data():
    import numpy as np
    assert sha(RAW)==RAW_SHA and sha(PROTOCOL)==PROTOCOL_SHA
    raw=np.loadtxt(RAW,delimiter='\t');splits=np.load(PROTOCOL);train=splits['forda_train'];dev=splits['forda_validation']
    assert len(train)==2880 and len(dev)==721 and not set(train)&set(dev)
    assert raw.shape==(3601,501) and set(raw[:,0])=={-1.,1.}
    x=raw[:,None,1:].astype(np.float32);y=(raw[:,0]==1).astype(np.int64);assert np.isfinite(x).all()
    return x,y,train,dev


def fit_part(output,part,stop_at):
    started=time.perf_counter();signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',NUMBA_NUM_THREADS='2',NUMBA_CACHE_DIR=str(CACHE),CUDA_VISIBLE_DEVICES='-1')
    import socket
    def offline(*args,**kwargs):raise RuntimeError('Network disabled in experiment worker')
    socket.socket.connect=offline
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).name=='FordA_TEST.tsv':raise PermissionError('Official FordA TEST stays closed')
    sys.addaudithook(audit)
    import numpy as np
    import joblib
    from numba import get_num_threads
    from sktime.transformations.rocket import MiniRocket
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import RidgeClassifierCV
    from threadpoolctl import threadpool_limits,threadpool_info
    cfg=json.loads((output/'config.json').read_text());folder=output/part;folder.mkdir()
    assert {name:metadata.version(name) for name in PACKAGES}==cfg['versions']
    for path,digest in {**cfg['source_sha256'],**cfg['library_source_sha256']}.items():assert sha(path)==digest
    def check():
        if STOP or time.time()>=stop_at:
            save(folder/'result.json',{'status':'partial','part':part,'reason':'signal_or_session_window'});raise SystemExit(0)
    check();timing={'imports_seconds':time.perf_counter()-started}
    if cfg['qa']:
        train,y,probe,probe_y=synthetic();dev=probe.copy();dev_y=probe_y.copy();train_ids=np.arange(48);dev_ids=np.arange(48,64)
        if part=='changed-development':dev=-2*dev+1
    else:
        all_x,all_y,train_ids,dev_ids=real_data()
        if cfg['mode']=='preflight':
            chosen=np.random.default_rng(1408).permutation(train_ids)[:512];train=all_x[chosen[:128]];y=all_y[chosen[:128]];dev=all_x[chosen];dev_y=all_y[chosen];train_ids=chosen[:128];dev_ids=chosen;probe=dev[:16];probe_y=dev_y[:16]
        else:train=all_x[train_ids];y=all_y[train_ids];dev=all_x[dev_ids];dev_y=all_y[dev_ids];probe=dev[:16];probe_y=dev_y[:16]
    np.savez(folder/'identities.npz',train=train_ids,development=dev_ids)
    train_sha=hashlib.sha256(train.tobytes()+y.tobytes()).hexdigest();dev_sha=hashlib.sha256(dev.tobytes()).hexdigest()
    rocket=MiniRocket(num_kernels=10000,max_dilations_per_kernel=32,n_jobs=2,random_state=cfg['seed'])
    with threadpool_limits(limits=2):
        t=time.perf_counter();rocket.fit(train);timing['transform_fit_including_any_JIT_seconds']=time.perf_counter()-t;joblib.dump(rocket,folder/'transformer.joblib');check()
        t=time.perf_counter();features=rocket.transform(train).to_numpy(dtype=np.float32);timing['train_transform_seconds']=time.perf_counter()-t
        assert features.shape==(len(train),9996) and rocket.num_kernels_==9996 and np.isfinite(features).all();check()
        t=time.perf_counter();dev_features=rocket.transform(dev).to_numpy(dtype=np.float32);timing['development_transform_seconds']=time.perf_counter()-t
        chunked=np.concatenate([rocket.transform(dev[i:i+7]).to_numpy(dtype=np.float32) for i in range(0,min(len(dev),28),7)])
        np.testing.assert_array_equal(chunked,dev_features[:len(chunked)])
        constant=rocket.transform(np.zeros((4,1,500),dtype=np.float32)).to_numpy(dtype=np.float32);assert np.isfinite(constant).all();check()
        if cfg['mode']=='preflight':
            report={'status':'complete','part':part,'mode':'preflight','train_shape':list(train.shape),'probe_shape':list(dev.shape),'features':9996,'threads':get_num_threads(),'chunk_verified':True,'constant_probe_finite':True,'timing':timing,'wall_seconds':time.perf_counter()-started,'train_only':True,'development_accuracy_computed':False,'official_test_scored':False,'versions':cfg['versions']}
            save(folder/'result.json',report);print(json.dumps(report),flush=True);return
        scaler=StandardScaler(with_mean=False);t=time.perf_counter();z=scaler.fit_transform(features)
        ridge=RidgeClassifierCV(alphas=np.logspace(-3,3,10),cv=None,scoring=None,class_weight=None);ridge.fit(z,y);timing['scaler_and_ridge_fit_seconds']=time.perf_counter()-t
        assert np.isfinite(ridge.coef_).all() and np.isfinite(scaler.scale_).all();check()
        model={'rocket':rocket,'scaler':scaler,'ridge':ridge};joblib.dump(model,folder/'model.joblib')
        arrays={**{f'rocket_{i}':v for i,v in enumerate(rocket.parameters)},'scaler_mean':scaler.mean_,'scaler_scale':scaler.scale_,'scaler_var':scaler.var_,'ridge_coef':ridge.coef_,'ridge_intercept':ridge.intercept_,'classes':ridge.classes_,'alpha':np.array(ridge.alpha_)}
        np.savez_compressed(folder/'fitted-arrays.npz',**arrays)
        t=time.perf_counter();scaled=scaler.transform(dev_features);margins=ridge.decision_function(scaled);prediction=ridge.predict(scaled);timing['development_scaler_and_predict_seconds']=time.perf_counter()-t
        np.savez_compressed(folder/'predictions.npz',row_id=dev_ids,labels=dev_y,margin=margins,prediction=prediction)
        restored=joblib.load(folder/'model.joblib');again=restored['ridge'].decision_function(restored['scaler'].transform(restored['rocket'].transform(dev)))
        np.testing.assert_allclose(again,margins,atol=1e-10,rtol=1e-10);np.testing.assert_array_equal(restored['ridge'].predict(restored['scaler'].transform(restored['rocket'].transform(dev))),prediction)
        common=rocket.transform(probe).to_numpy(dtype=np.float32);probe_margin=ridge.decision_function(scaler.transform(common));probe_pred=ridge.predict(scaler.transform(common));np.savez(folder/'common-probe.npz',margin=probe_margin,prediction=probe_pred,labels=probe_y)
        assert np.isfinite(scaler.transform(constant)).all() and get_num_threads()==2
        pools=[{'api':p['internal_api'],'threads':p['num_threads']} for p in threadpool_info()];assert all(p['threads']<=2 for p in pools)
    confusion=np.bincount(dev_y*2+prediction,minlength=4).reshape(2,2);recalls=np.diag(confusion)/confusion.sum(1)
    report={'status':'complete','part':part,'mode':cfg['mode'],'seed':cfg['seed'],'train_shape':list(train.shape),'development_shape':list(dev.shape),'features':9996,'threads':2,'thread_pools':pools,'class_order':ridge.classes_.tolist(),'selected_alpha':float(ridge.alpha_),'alpha_selection':'ridge-only analytic TRAIN leave-one-out squared error conditional on TRAIN-fitted transform/scaler; no outer development selection','reload_verified':True,'chunk_verified':True,'constant_probe_finite':True,'training_input_sha256':train_sha,'development_input_sha256':dev_sha,'development_accuracy':float((prediction==dev_y).mean()),'development_correct':int((prediction==dev_y).sum()),'development_count':len(dev_y),'development_balanced_accuracy':float(recalls.mean()),'confusion':confusion.tolist(),'class_recall':recalls.tolist(),'timing':timing,'wall_seconds':time.perf_counter()-started,'fit_seconds':sum(timing[k] for k in ['transform_fit_including_any_JIT_seconds','train_transform_seconds','scaler_and_ridge_fit_seconds']),'official_test_scored':False,'model_sha256':sha(folder/'model.joblib'),'prediction_sha256':sha(folder/'predictions.npz'),'versions':cfg['versions']}
    if cfg['qa']:report['synthetic_holdout_accuracy']=float((probe_pred==probe_y).mean())
    save(folder/'result.json',report);print(json.dumps({'part':part,'status':'complete','accuracy':report['development_accuracy'],'seconds':report['wall_seconds']}),flush=True)


def worker(output,stop_at):
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    cfg=json.loads((output/'config.json').read_text());assert family_used()==cfg['family_previous_seconds']
    for source,digest in cfg['source_sha256'].items():
        assert sha(source)==digest;dest=output/'code-snapshot'/Path(source).relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(Path(source).read_bytes())
    save(output/'source-snapshot.json',cfg['source_sha256'])
    parts=['first','changed-development'] if cfg['qa'] else ['timing'] if cfg['mode']=='preflight' else ['fit'];results=[]
    for part in parts:
        if STOP or time.time()>=stop_at:save(output/'result.json',{'status':'partial','reason':'signal_or_session_window','parts':results});return
        with (output/(part+'.log')).open('w') as log:
            p=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__).resolve()),'--part',part,'--output',str(output),'--stop-at',str(stop_at)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            while p.poll() is None:
                if STOP:p.terminate()
                time.sleep(.1)
            code=p.wait()
        path=output/part/'result.json'
        if code!=0 or not path.exists():save(output/'result.json',{'status':'failed','part':part,'returncode':code,'parts':results});raise SystemExit(1)
        r=json.loads(path.read_text());results.append(r)
        if r['status']!='complete':save(output/'result.json',{'status':'partial','parts':results});return
    comparison={}
    if cfg['qa']:
        import numpy as np
        a=np.load(output/'first/fitted-arrays.npz');b=np.load(output/'changed-development/fitted-arrays.npz')
        assert a.files==b.files
        for k in a.files:np.testing.assert_allclose(a[k],b[k],atol=1e-10,rtol=1e-10)
        pa=np.load(output/'first/common-probe.npz');pb=np.load(output/'changed-development/common-probe.npz');np.testing.assert_allclose(pa['margin'],pb['margin'],atol=1e-10,rtol=1e-10);np.testing.assert_array_equal(pa['prediction'],pb['prediction'])
        comparison={'same_seed_training_parameters_match':True,'same_seed_probe_margins_match':True}
    save(output/'result.json',{'status':'complete','qa':cfg['qa'],'mode':cfg['mode'],'seed':cfg['seed'],'official_test_scored':False,'exploratory_development_only':True,'parts':results,**comparison})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');p.add_argument('--preflight',action='store_true');p.add_argument('--seed',type=int,choices=[401,402,403],default=401);p.add_argument('--worker',action='store_true');p.add_argument('--part');p.add_argument('--stop-at',type=float);args=p.parse_args();output=args.output.resolve()
    if args.part:fit_part(output,args.part,args.stop_at);return
    if args.worker:worker(output,args.stop_at);return
    assert not(args.qa and args.preflight)
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    plan=json.loads(FAMILY.read_text());used=family_used();window=min(300 if args.qa or args.preflight else 600,plan['aggregate_seconds']-used)
    assert plan['aggregate_seconds']==7200 and plan['seeds']==[401,402,403] and window>30
    environment=json.loads((ROOT/'reports/minirocket-environment-20261015.json').read_text());assert sha(ROOT/'requirements-minirocket.lock.txt')==environment['lock_sha256']
    sources=[Path(__file__).resolve(),ROOT/'docs/forda-minirocket.md',ROOT/'requirements-minirocket.in',ROOT/'requirements-minirocket.lock.txt',FAMILY,COURSE/'RESEARCH-BASELINES-2026-10-15.md',COURSE/'research_stage.py',ROOT/'scripts/run_forda_study_queue.py',ROOT/'scripts/run_weather.py']
    recipe={'worker_script':str(Path(__file__).resolve()),'qa':args.qa,'mode':'qa' if args.qa else 'preflight' if args.preflight else 'fit','seed':args.seed,'experiment_family':'forda-baselines-20261015','family_previous_seconds':used,'source_sha256':{str(path):sha(path) for path in sources},'versions':environment['versions'],'library_source_sha256':environment['library_source_sha256'],'raw_train_sha256':RAW_SHA,'split_sha256':PROTOCOL_SHA,'numba_cache_directory':str(CACHE),'numba_cache_existed_before_stage':CACHE.exists(),'num_kernels_requested':10000,'actual_features':9996,'max_dilations':32,'scaler':'StandardScaler(with_mean=False)','ridge_alphas':[10**(-3+i*6/9) for i in range(10)],'ridge_cv':None,'ridge_scoring':None,'class_weight':None}
    try:r=run_stage(output,recipe,window,PYTHON)
    except (ValueError,RuntimeError) as error:p.error(str(error))
    print(json.dumps(r,indent=2))
    if r['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
