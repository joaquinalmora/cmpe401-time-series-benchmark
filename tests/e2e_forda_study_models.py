"""Bounded real model mechanism/serialization checks on synthetic data only."""
import json,os
from pathlib import Path
import signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];MODULE=ROOT/'scripts/forda_study_models.py'
assert MODULE.exists(),'Missing attention-study model builder'


def worker(out):
 os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1',TF_CPP_MIN_LOG_LEVEL='2')
 import tensorflow as tf
 tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
 import keras,numpy as np
 sys.path.insert(0,str(ROOT/'scripts'))
 from forda_study_models import build_model,ARCHITECTURE
 rng=np.random.default_rng(401);x=rng.normal(size=(2,500,1)).astype('float32');labels=np.array([0,1]);permutation=rng.permutation(500)
 models={};checks={}
 for arm in ('M','P','A','AP'):
  model=build_model(arm);models[arm]=model
  before=model(x,training=False).numpy();assert before.shape==(2,2);np.testing.assert_allclose(before.sum(axis=1),1,atol=1e-6)
  if arm!='M':
   norm=keras.Model(model.input,model.get_layer('block0_norm1').output)(x,training=False).numpy();assert np.std(norm,axis=-1).mean()>.1
  model.compile(optimizer=keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy')
  weights=[w.numpy().copy() for w in model.trainable_variables];loss=float(model.train_on_batch(x,labels));assert np.isfinite(loss);assert any(not np.array_equal(a,b.numpy()) for a,b in zip(weights,model.trainable_variables))
  predicted=model(x,training=False).numpy();path=out/f'{arm}.keras';model.save(path);restored=keras.models.load_model(path);np.testing.assert_allclose(predicted,restored(x,training=False).numpy(),rtol=1e-5,atol=1e-6)
  checks[arm]={'parameters':model.count_params(),'train_loss':loss,'reload_matches':True}
 # Rebuild for matched initialization and intervention checks, independent of updates.
 a=build_model('A');ap=build_model('AP');p=build_model('P')
 for name in ('projection','head_hidden','class_output'):
  for other in (a,p):
   for left,right in zip(ap.get_layer(name).get_weights(),other.get_layer(name).get_weights()):np.testing.assert_array_equal(left,right)
 for block in range(2):
  for left,right in zip(a.get_layer(f'block{block}_attention').get_weights(),ap.get_layer(f'block{block}_attention').get_weights()):np.testing.assert_array_equal(left,right)
 np.testing.assert_allclose(a(x,training=False),a(x[:,permutation],training=False),rtol=1e-5,atol=1e-6)
 delta=float(np.max(np.abs(ap(x,training=False).numpy()-ap(x[:,permutation],training=False).numpy())));assert delta>1e-7
 with tf.GradientTape() as tape:
  probability=ap(x,training=False);loss=keras.losses.sparse_categorical_crossentropy(labels,probability);loss=tf.reduce_mean(loss)
 variables=ap.get_layer('block0_attention').trainable_variables;gradients=tape.gradient(loss,variables);gradient_norms={}
 for term in ('query','key','value'):
  selected=[g for v,g in zip(variables,gradients) if term in v.path and 'kernel' in v.path];assert selected
  norm=float(sum(tf.reduce_sum(tf.abs(g)).numpy() for g in selected));assert np.isfinite(norm) and norm>0;gradient_norms[term]=norm
 baseline=ap(x,training=False).numpy();gate=ap.get_layer('block0_attention_output');gate.scale=0.;intervened=ap(x,training=False).numpy();intervention=float(np.max(np.abs(baseline-intervened)));assert intervention>1e-7
 (out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'synthetic_only':True,'architecture':ARCHITECTURE,'arms':checks,'qkv_gradient_l1':gradient_norms,'AP_signal_permutation_max_difference':delta,'AP_attention_intervention_max_difference':intervention,'float_tolerance':{'rtol':1e-5,'atol':1e-6}},indent=2))


if __name__=='__main__':
 if '--worker' in sys.argv:worker(Path(sys.argv[-1]));raise SystemExit()
 import datetime as dt,psutil
 out=ROOT/'outputs'/('forda-study-models-qa-'+dt.datetime.now().strftime('%Y%m%dT%H%M%S%f'));out.mkdir()
 started=time.monotonic();peak=0;reason=None
 with (out/'worker.log').open('w') as log:
  proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while proc.poll() is None:
   try:
    p=psutil.Process(proc.pid);peak=max(peak,sum(x.memory_info().rss for x in [p]+p.children(recursive=True)))
   except psutil.NoSuchProcess:pass
   if peak>3000000000 or time.monotonic()-started>=300:
    reason='resource_limit';os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    break
   time.sleep(.2)
 (out/'supervisor.json').write_text(json.dumps({'returncode':proc.returncode,'reason':reason,'wall_seconds':time.monotonic()-started,'peak_tree_rss_bytes':peak},indent=2));print(out)
 assert proc.returncode==0 and not reason,(out/'worker.log').read_text()
