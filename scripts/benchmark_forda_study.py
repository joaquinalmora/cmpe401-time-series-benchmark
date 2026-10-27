"""Bounded sequential resource pilots; no accuracy selection and no main training."""
import argparse,ast,datetime as dt,hashlib,json,os
from pathlib import Path
import signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z'
ARMS=('M','P','A','AP')
COUNTS={'M':64386,'P':21570,'A':21634,'AP':21634}
STOP=False

def request_stop(signum,frame):
 global STOP
 STOP=True


def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def worker(out,arm):
 started=time.perf_counter()
 os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1',TF_CPP_MIN_LOG_LEVEL='2',KERAS_HOME=str(ROOT/'data/keras-cache'))
 import socket
 def offline(*a,**kw):raise RuntimeError('Network disabled')
 socket.socket.connect=offline
 import tensorflow as tf
 tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
 import keras,numpy as np
 from forda_study_models import build_model,ARCHITECTURE
 imported=time.perf_counter();freeze=json.loads((out/'freeze.json').read_text());cell=out/arm
 for source in freeze['sources']:assert sha(Path(source['path']))==source['sha256'],'Frozen source changed'
 keras.utils.set_random_seed(401)
 data=np.load(PROTOCOL/'protocol-data.npz');train=data['forda_train'];development=data['forda_validation']
 assert len(train)==2880 and len(development)==721 and not set(train)&set(development)
 updates=2 if freeze['qa'] else 64
 rows=np.random.default_rng(401).permutation(train)[:updates*8];dev=development[:16] if freeze['qa'] else development
 assert len(set(rows))==len(rows)
 raw=np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv',delimiter='\t');x=raw[:,1:,None].astype('float32');y=(raw[:,0]==1).astype('int32')
 assert x.shape==(3601,500,1) and np.isfinite(x).all()
 np.savez(cell/'row-indices.npz',train=rows,development=dev)
 loaded=time.perf_counter();model=build_model(arm,seed=401);assert model.count_params()==freeze['parameters'][arm]
 model.compile(optimizer=keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy',run_eagerly=True)
 model.optimizer.build(model.trainable_variables)
 initial=[v.numpy().copy() for v in model.trainable_variables]
 built=time.perf_counter();losses=[];update_seconds=[]
 for start in range(0,len(rows),8):
  tick=time.perf_counter();model.reset_metrics();loss=float(model.train_on_batch(x[rows[start:start+8]],y[rows[start:start+8]]));assert np.isfinite(loss);losses.append(loss);update_seconds.append(time.perf_counter()-tick)
 trained=time.perf_counter();assert int(model.optimizer.iterations.numpy())==updates
 changed=any(not np.array_equal(a,b.numpy()) for a,b in zip(initial,model.trainable_variables));assert changed
 probabilities=[];development_seconds=[]
 for start in range(0,len(dev),8):
  tick=time.perf_counter();p=model(x[dev[start:start+8]],training=False).numpy();assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6);probabilities.append(p);development_seconds.append(time.perf_counter()-tick)
 probabilities=np.concatenate(probabilities);evaluated=time.perf_counter()
 checkpoint=cell/'pilot.keras';model.save(checkpoint);saved=time.perf_counter();restored=keras.models.load_model(checkpoint);reloaded=time.perf_counter()
 assert int(restored.optimizer.iterations.numpy())==updates
 restored_probabilities=np.concatenate([restored(x[dev[start:start+8]],training=False).numpy() for start in range(0,len(dev),8)])
 np.testing.assert_allclose(probabilities,restored_probabilities,rtol=1e-5,atol=1e-6)
 verified=time.perf_counter();np.savez_compressed(cell/'reload-predictions.npz',before=probabilities,after=restored_probabilities)
 # Exclude the first update's graph/backend startup when projecting steady eager cost.
 steady=update_seconds[1:];mean_update=float(np.mean(steady));mean_dev=float(np.mean(development_seconds));checkpoint_seconds=saved-evaluated
 epoch_projection=360*mean_update+91*mean_dev+checkpoint_seconds
 result={'status':'complete','purpose':'resource feasibility only; not architecture selection or main training','qa':freeze['qa'],'arm':arm,'parameters':model.count_params(),'architecture':ARCHITECTURE,'optimizer_steps':updates,'training_rows':len(rows),'development_rows':len(dev),'threads':tf.config.threading.get_intra_op_parallelism_threads(),'finite_losses':True,'training_loss_verification':losses,'changed_trainable_weights':changed,'reload_predictions_match':True,'reload_optimizer_steps_match':True,'checkpoint_sha256':sha(checkpoint),'row_indices_sha256':sha(cell/'row-indices.npz'),'freeze_sha256':sha(out/'freeze.json'),'versions':{'python':sys.version.split()[0],'tensorflow':tf.__version__,'keras':keras.__version__,'numpy':np.__version__},'seconds':{'imports_backend':imported-started,'data_load_binding':loaded-imported,'build_compile_optimizer':built-loaded,'training':trained-built,'development_forward':evaluated-trained,'checkpoint_save':saved-evaluated,'checkpoint_reload':reloaded-saved,'reload_forward_verification':verified-reloaded,'worker_total':verified-started},'update_seconds':update_seconds,'development_batch_seconds':development_seconds,'projection':{'train_batches':360,'development_batches':91,'mean_steady_update_seconds':mean_update,'mean_development_batch_seconds':mean_dev,'checkpoint_save_seconds':checkpoint_seconds,'epoch_seconds':epoch_projection,'20_epochs_seconds':20*epoch_projection,'50_epochs_seconds':50*epoch_projection,'limits':'Extrapolation from64 updates, one development pass and one checkpoint; excludes variability and future runner overhead. QA projections are not budget evidence.'}}
 dump(cell/'result.json',result)


def supervise(out,arm):
 import psutil
 cell=out/arm;cell.mkdir();started=time.monotonic();peak=0;reason=None
 with (cell/'worker.log').open('x') as log:
  proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--arm',arm,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while proc.poll() is None:
   try:
    parent=psutil.Process(proc.pid);peak=max(peak,sum(p.memory_info().rss for p in [parent]+parent.children(recursive=True)))
   except psutil.NoSuchProcess:pass
   if STOP:reason='interrupted'
   if peak>3000000000:reason='memory_limit'
   if time.monotonic()-started>=300:reason='wall_limit'
   if reason:
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    break
   time.sleep(.2)
 complete=proc.returncode==0 and not reason and (cell/'result.json').exists()
 record={'arm':arm,'status':'complete' if complete else 'partial','returncode':proc.returncode,'reason':reason,'wall_seconds':time.monotonic()-started,'peak_tree_rss_bytes':peak,'limits':{'seconds':300,'tree_rss_bytes':3000000000},'result_sha256':sha(cell/'result.json') if (cell/'result.json').exists() else None}
 dump(cell/'supervisor.json',record);return record


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
 args=p.parse_args();out=args.output.resolve()
 if args.worker:worker(out,args.arm);return
 if out.exists():p.error('existing output refused')
 signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
 audit=json.loads((ROOT/'reports/data-audit.json').read_text());raw=next(row for row in audit['files'] if row['path']=='data/forda/FordA_TRAIN.tsv')
 assert sha(ROOT/raw['path'])==raw['sha256']
 protocol_receipt=json.loads((PROTOCOL/'e2e-receipt.json').read_text());assert protocol_receipt['passed'] and sha(PROTOCOL/'protocol-data.npz')==protocol_receipt['derivative_sha256']
 sources=[ROOT/raw['path'],PROTOCOL/'protocol-data.npz',PROTOCOL/'e2e-receipt.json',ROOT/'scripts/forda_study_models.py',Path(__file__).resolve()]
 architecture_node=next(node for node in ast.parse((ROOT/'scripts/forda_study_models.py').read_text()).body if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='ARCHITECTURE' for target in node.targets))
 # The metadata contains list(ARMS); resolve that single literal expression explicitly.
 architecture=ast.literal_eval(ast.Dict(keys=[key for key in architecture_node.value.keys if not (isinstance(key,ast.Constant) and key.value=='arms')],values=[value for key,value in zip(architecture_node.value.keys,architecture_node.value.values) if not (isinstance(key,ast.Constant) and key.value=='arms')]))
 architecture['arms']=list(ARMS)
 out.mkdir(parents=True)
 dump(out/'freeze.json',{'qa':args.qa,'architecture':architecture,'sources':[{'path':str(path),'sha256':sha(path)} for path in sources],'parameters':COUNTS,'settings':{'seed':401,'batch':8,'optimizer':'Adam','learning_rate':.0001,'run_eagerly':True,'epoch_shuffle':'default_rng401 permutation of verified TRAIN-only2880indices','updates':2 if args.qa else 64,'development_rows':16 if args.qa else 721,'threads':2,'GPU':False},'created':dt.datetime.now(dt.timezone.utc).isoformat(),'purpose':'timing only; fresh starts required for main experiment'})
 records=[]
 for arm in ARMS:
  record=supervise(out,arm);records.append(record);print(f'{arm}: {record["status"]}',flush=True)
  if record['status']!='complete':break
 dump(out/'receipt.json',{'status':'complete' if len(records)==4 and all(r['status']=='complete' for r in records) else 'partial','qa':args.qa,'arms':records,'freeze_sha256':sha(out/'freeze.json')})
 if len(records)!=4 or any(r['status']!='complete' for r in records):raise SystemExit(1)

if __name__=='__main__':main()
