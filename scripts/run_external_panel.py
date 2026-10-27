"""Variable-length, TRAIN-only external reference pilots; historical runners stay untouched."""
import argparse,hashlib,json,math,os,signal,sys,time
import importlib.metadata as metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STOP=False

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def stop(*args):
 global STOP;STOP=True

def split(y,seed):
 import numpy as np
 classes,counts=np.unique(y,return_counts=True);n=math.ceil(len(y)*.2);fraction=counts*n/len(y);allocation=np.floor(fraction).astype(int)
 for i in sorted(range(len(classes)),key=lambda i:(-(fraction[i]-allocation[i]),classes[i]))[:n-int(allocation.sum())]:allocation[i]+=1
 rng=np.random.default_rng(seed);train=[];dev=[]
 for label,count in zip(classes,allocation,strict=True):
  ids=rng.permutation(np.flatnonzero(y==label));assert 0<count<len(ids),'Class absent from a partition';dev.extend(ids[:count]);train.extend(ids[count:])
 return np.sort(train),np.sort(dev)

def load(cfg):
 import numpy as np
 p=Path(cfg['train_path']);assert '_TEST' not in p.name and sha(p)==cfg['train_sha256'],'TRAIN identity mismatch'
 a=np.loadtxt(p,delimiter='\t');assert a.shape==(cfg['count'],cfg['length']+1) and np.isfinite(a).all()
 classes=np.unique(a[:,0]);assert len(classes)==2
 y=np.searchsorted(classes,a[:,0]).astype('int64');x=a[:,1:].astype('float32');tr,dv=split(y,cfg.get('split_seed',431))
 hashes=[hashlib.sha256(row.tobytes()).hexdigest() for row in x];assert not set(hashes[i] for i in tr)&set(hashes[i] for i in dv),'Exact TRAIN feature duplicate crosses development split'
 return x[:,:,None],y,tr,dv,classes.tolist()

def setup(cfg):
 os.environ.update(CUDA_VISIBLE_DEVICES='-1',KERAS_BACKEND='tensorflow',TF_CPP_MIN_LOG_LEVEL='2',TF_DETERMINISTIC_OPS='1',TF_ENABLE_ONEDNN_OPTS='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',NUMBA_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',NUMBA_CACHE_DIR=str(ROOT/'outputs/external-panel-20261018-numba-cache'))
 import socket
 def offline(*a,**k):raise RuntimeError('No network in fitting worker')
 socket.socket.connect=offline
 def audit(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).name.upper().endswith(('_TEST.TSV','_TEST.TS','_TEST.TXT')):raise PermissionError('All official TEST files remain closed')
 sys.addaudithook(audit)
 for p,d in cfg.get('source_sha256',{}).items():assert sha(p)==d,'Frozen source mismatch'
 for package,version in cfg.get('versions',{}).items():assert metadata.version(package)==version,'Frozen runtime mismatch'
 for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,stop)

def metric(y,p):
 import numpy as np
 c=np.bincount(y*2+p,minlength=4).reshape(2,2);rec=np.diag(c)/c.sum(1)
 return {'accuracy':float((y==p).mean()),'balanced_accuracy':float(rec.mean()),'confusion':c.tolist(),'class_recall':rec.tolist()}

def neural(cfg,out,deadline):
 import tensorflow as tf
 tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
 import keras,numpy as np
 x,y,tr,dv,classes=load(cfg);seed=cfg['seed'];keras.utils.set_random_seed(seed);inputs=keras.Input((cfg['length'],1));arm=cfg['model'];z=inputs
 if arm=='M':
  z=keras.layers.Flatten()(z);z=keras.layers.Dense(128,activation='relu',kernel_initializer=keras.initializers.GlorotUniform(seed=seed+500))(z);z=keras.layers.Dropout(.4,seed=seed+501)(z)
  z=keras.layers.Dense(2,activation='softmax',kernel_initializer=keras.initializers.GlorotUniform(seed=seed+502))(z)
 else:
  for i in range(3):z=keras.layers.Conv1D(64,3,padding='same',name=f'conv{i}')(z);z=keras.layers.BatchNormalization(name=f'bn{i}')(z);z=keras.layers.ReLU()(z)
  z=keras.layers.GlobalAveragePooling1D()(z);z=keras.layers.Dense(2,activation='softmax')(z)
 model=keras.Model(inputs,z);rate=.0001 if arm=='M' else .001;batch=8 if arm=='M' else 32
 model.compile(optimizer=keras.optimizers.Adam(rate),loss='sparse_categorical_crossentropy',run_eagerly=True);model.optimizer.build(model.trainable_variables)
 if cfg.get('timing'):
  times=[]
  for i in range(37):
   ids=np.random.default_rng(500+i).permutation(tr)[:batch];model.reset_metrics();t=time.perf_counter();loss=float(model.train_on_batch(x[ids],y[ids]));assert np.isfinite(loss)
   if i>=5:times.append(time.perf_counter()-t)
  t=time.perf_counter();model.save(out/'timing.keras');restored=keras.models.load_model(out/'timing.keras');save_reload=time.perf_counter()-t
  t=time.perf_counter();p=np.concatenate([restored(x[tr[j:j+batch]],training=False).numpy() for j in range(0,len(tr),batch)]);forward=time.perf_counter()-t;assert np.isfinite(p).all()
  return {'status':'complete','timing_only':True,'dataset':cfg['dataset'],'model':arm,'mean_update_seconds':float(np.mean(times)),'max_update_seconds':float(max(times)),'warmups':5,'timed_updates':32,'checkpoint_save_reload_seconds':save_reload,'training_forward_seconds':forward,'projected_full_fit_seconds':(50 if arm=='M' else 100)*(math.ceil(len(tr)/batch)*float(np.mean(times))+forward*len(dv)/len(tr)+save_reload),'development_accuracy_computed':False,'test_scored':False}
 epochs=cfg.get('epochs',50 if arm=='M' else 100);patience=10 if arm=='M' else 20;wait=lrwait=0;best=None;history=[];best_epoch=None
 for epoch in range(epochs):
  order=np.random.default_rng(seed+epoch).permutation(tr);total=0.
  for j in range(0,len(order),batch):
   if STOP or time.time()>=deadline:
    model.save(out/'partial.keras');return {'status':'partial','reason':'signal_or_session_window','completed_epochs':len(history),'history':history,'epoch':epoch,'batch_offset':j,'checkpoint':'partial.keras','resume_supported':False,'test_scored':False}
   ids=order[j:j+batch];model.reset_metrics();loss=float(model.train_on_batch(x[ids],y[ids]));assert np.isfinite(loss);total+=loss*len(ids)
  p=np.concatenate([model(x[dv[j:j+batch]],training=False).numpy() for j in range(0,len(dv),batch)]);assert np.isfinite(p).all();ce=float(-np.log(np.clip(p[np.arange(len(dv)),y[dv]],1e-7,1)).mean())
  if best is None or ce<best:best=ce;best_epoch=epoch+1;wait=lrwait=0;np.savez_compressed(out/'selected-epoch-probabilities.npz',probability=p);model.save(out/'best.keras')
  else:
   wait+=1;lrwait+=1
   if arm=='FCN' and lrwait>=10:model.optimizer.learning_rate.assign(max(.0001,float(model.optimizer.learning_rate.numpy())*.5));lrwait=0
  history.append({'epoch':epoch+1,'training_cross_entropy':total/len(tr),'development_cross_entropy':ce,'development_accuracy':float((p.argmax(1)==y[dv]).mean()),'next_learning_rate':float(model.optimizer.learning_rate.numpy())})
  save(out/'progress-fit.json',{'status':'running','history':history,'best_epoch':best_epoch});print(json.dumps({'dataset':cfg['dataset'],'model':arm,'seed':seed,**history[-1]}),flush=True)
  if wait>=patience:break
 restored=keras.models.load_model(out/'best.keras');p=np.concatenate([restored(x[dv[j:j+batch]],training=False).numpy() for j in range(0,len(dv),batch)])
 selected=np.load(out/'selected-epoch-probabilities.npz')['probability'];np.testing.assert_allclose(p,selected,rtol=1e-7,atol=1e-7)
 selected_ce=float(-np.log(np.clip(p[np.arange(len(dv)),y[dv]],1e-7,1)).mean());assert abs(selected_ce-history[best_epoch-1]['development_cross_entropy'])<1e-7
 np.savez_compressed(out/'development-predictions.npz',row=dv,labels=y[dv],probability=p)
 return {'status':'complete','dataset':cfg['dataset'],'model':arm,'seed':seed,'classes':classes,'input_shape':[cfg['length'],1],'train_count':len(tr),'development_count':len(dv),'train_ids':tr.tolist(),'development_ids':dv.tolist(),'fit_train_development_disjoint':True,'reload_verified':True,'reload_verified_against_selected_epoch':True,'selected_cross_entropy_matches_history':True,'history':history,'best_epoch':best_epoch,'development_predictions':p.argmax(1).tolist(),'development':metric(y[dv],p.argmax(1)),'parameters':model.count_params(),'test_scored':False,'resume_supported':False}

def rocket(cfg,out,deadline):
 import numpy as np,joblib
 from sktime.transformations.rocket import MiniRocket
 from sklearn.preprocessing import StandardScaler
 from sklearn.linear_model import RidgeClassifierCV
 from threadpoolctl import threadpool_limits
 x,y,tr,dv,classes=load(cfg);x=x.transpose(0,2,1);start=time.perf_counter()
 with threadpool_limits(limits=2):
  transform=MiniRocket(num_kernels=10000,max_dilations_per_kernel=32,n_jobs=2,random_state=cfg['seed']);transform.fit(x[tr]);features=transform.transform(x[tr]).to_numpy(dtype=np.float32);assert features.shape==(len(tr),9996)
  scaler=StandardScaler(with_mean=False);features=scaler.fit_transform(features);ridge=RidgeClassifierCV(alphas=np.logspace(-3,3,10));ridge.fit(features,y[tr]);fit_seconds=time.perf_counter()-start
  if cfg.get('timing'):
   joblib.dump({'transform':transform,'scaler':scaler,'ridge':ridge},out/'timing.joblib');restored=joblib.load(out/'timing.joblib');probe=x[tr[:8]];np.testing.assert_array_equal(restored['ridge'].predict(restored['scaler'].transform(restored['transform'].transform(probe))),ridge.predict(scaler.transform(transform.transform(probe))))
   return {'status':'complete','timing_only':True,'dataset':cfg['dataset'],'model':'MiniRocket','full_TRAIN_fit':True,'fit_seconds':fit_seconds,'development_accuracy_computed':False,'test_scored':False,'weight_transfer_to_scientific_fit':False}
  predictions=[];margins=[]
  for i in range(0,len(dv),128):
   z=scaler.transform(transform.transform(x[dv[i:i+128]]));predictions.extend(ridge.predict(z).tolist());margins.extend(ridge.decision_function(z).tolist())
  joblib.dump({'transform':transform,'scaler':scaler,'ridge':ridge},out/'model.joblib');restored=joblib.load(out/'model.joblib');probe=x[dv[:8]];np.testing.assert_array_equal(restored['ridge'].predict(restored['scaler'].transform(restored['transform'].transform(probe))),np.array(predictions)[:8])
  np.savez_compressed(out/'fitted-state.npz',**{f'transform_{i}':v for i,v in enumerate(transform.parameters)},scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,ridge_coef=ridge.coef_,ridge_intercept=ridge.intercept_)
 np.savez_compressed(out/'development-predictions.npz',row=dv,labels=y[dv],prediction=predictions,margin=margins)
 return {'status':'complete','dataset':cfg['dataset'],'model':'MiniRocket','seed':cfg['seed'],'classes':classes,'input_shape':[cfg['length'],1],'train_count':len(tr),'development_count':len(dv),'train_ids':tr.tolist(),'development_ids':dv.tolist(),'fit_train_development_disjoint':True,'reload_verified':True,'features':9996,'alpha':float(ridge.alpha_),'fit_seconds':fit_seconds,'development_predictions':predictions,'development':metric(y[dv],np.array(predictions)),'test_scored':False}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit-config',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-at',type=float,required=True);a=p.parse_args();out=a.output.resolve()
 if a.worker:
  cfg=json.loads((out/'config.json').read_text())['fit'];target=out/'fit';target.mkdir()
 else:
  cfg=json.loads(a.fit_config.read_text());out.mkdir();target=out
 setup(cfg);started=time.perf_counter();result=rocket(cfg,target,a.stop_at) if cfg['model']=='MiniRocket' else neural(cfg,target,a.stop_at);result['wall_seconds']=time.perf_counter()-started;result['train_sha256']=cfg['train_sha256'];result['config']=cfg;save(target/'result.json',result)
 if a.worker:save(out/'result.json',{'status':result['status'],'fit_result':'fit/result.json','test_scored':False})
if __name__=='__main__':main()
