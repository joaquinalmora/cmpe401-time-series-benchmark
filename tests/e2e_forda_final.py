"""Exactly-once assessment E2E using synthetic data and real serialized models.

Failure cases: changed frozen source/data/model bytes, live training lock, duplicate
claim, inference started without a cache, corrupt cache, metric/export failure after
inference, and promotion based on final rather than development scores. No official
TEST bytes are used by this test. Run only when the heavy-compute slot is idle.
"""
from pathlib import Path
from datetime import datetime,timezone
import subprocess,sys,json,hashlib,os,signal,time,fcntl,math,psutil
ROOT=Path(__file__).resolve().parents[1];SCORER=ROOT/'scripts/score_forda_final.py'
assert SCORER.exists(),'Missing frozen one-time FordA evaluator'
if '--worker' in sys.argv:
 OUT=Path(sys.argv[2])
else:
 # Supervise the complete E2E tree, including synthetic fixture construction.
 probe=(ROOT/'outputs/forda-study-training.lock').open('a')
 fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(probe,fcntl.LOCK_UN);probe.close()
 OUT=ROOT/'outputs'/('forda-final-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));OUT.mkdir()
 sys.path.insert(0,str(ROOT/'scripts'))
 from run_forda_study_queue import capture_owned,owned_alive,stop_owned
 interrupted=False
 def stop(*args):
  global interrupted
  interrupted=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 start=time.monotonic();peak=0;reason=None;cleanup=None
 with (OUT/'worker.log').open('w') as log:
  child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(OUT)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  owned={child.pid:{'pid':child.pid,'created':psutil.Process(child.pid).create_time(),'pgid':child.pid}}
  while child.poll() is None:
   capture_owned(child,OUT,owned)
   rss=0
   for identity in owned.values():
    if owned_alive(identity):
     try:rss+=psutil.Process(identity['pid']).memory_info().rss
     except psutil.NoSuchProcess:pass
   peak=max(peak,rss)
   if interrupted:reason='parent_signal'
   elif rss>3000000000:reason='memory'
   elif time.monotonic()-start>=575:reason='timeout'
   if reason:
    cleanup=stop_owned(child,OUT,owned,min(23,max(0,600-(time.monotonic()-start)-.2)));break
   time.sleep(.1)
  code=child.poll()
  if any(owned_alive(identity) for identity in owned.values()):
   cleanup=stop_owned(child,OUT,owned,min(5,max(0,600-(time.monotonic()-start)-.2)));reason=reason or 'surviving_child'
 control={'returncode':code,'termination_reason':reason,'wall_seconds':time.monotonic()-start,'peak_tree_rss_bytes':peak,'cleanup':cleanup,'limits':{'wall_seconds':600,'memory_bytes':3000000000,'cpu_threads':2}}
 (OUT/'supervisor.json').write_text(json.dumps(control,indent=2)+'\n')
 assert code==0 and reason is None and not any(owned_alive(i) for i in owned.values()),OUT/'worker.log'
 assert json.loads((OUT/'e2e-receipt.json').read_text())['passed']
 print(OUT/'e2e-receipt.json');raise SystemExit(0)
env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',TF_ENABLE_ONEDNN_OPTS='0')
def call(*args,expected=0):
 r=subprocess.run([sys.executable,'-B',str(SCORER),*map(str,args)],capture_output=True,text=True,timeout=300,env=env)
 assert (r.returncode==0)==(expected==0),r.stdout+r.stderr
 return r
# Fixture construction is a separate real backend process, sequential with evaluation.
fixture=subprocess.run([sys.executable,'-B','-c',r'''
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts')
import keras
from forda_study_models import build_model
root=Path(sys.argv[1]);study=root/'study';study.mkdir();baseline=root/'baseline';baseline.mkdir()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rng=np.random.default_rng(401);x=rng.normal(size=(8,500,1)).astype('float32');labels=np.array([1,1,1,0,1,1,1,0],dtype='int32')
np.savez(study/'qa-data.npz',x=x,labels=labels)
write(study/'plan.json',{'qa':True,'arms':['M','P','A','AP'],'seed':401,'qa_data':str(study/'qa-data.npz')})
write(study/'queue-state.json',{'status':'complete'})
for arm in ['M','P','A','AP','original']:
 folder=baseline if arm=='original' else study/arm;folder.mkdir(exist_ok=True)
 model=build_model('M' if arm=='original' else arm)
 head=model.get_layer('class_output');head.kernel.assign(np.zeros(head.kernel.shape,dtype='float32'));head.bias.assign([-3.,3.] if arm=='AP' else [3.,-3.])
 model.save(folder/'best.keras');np.savez(folder/'variables.npz',weight=model.weights[0].numpy())
 snapshot={'checkpoint_file':'best.keras','checkpoint_sha256':sha(folder/'best.keras'),'variables_file':'variables.npz','variables_sha256':sha(folder/'variables.npz')}
 config={'qa':True,'arm':arm,'plan_sha256':sha(study/'plan.json')};write(folder/'config.json',config)
 loss={'M':.6,'P':.7,'A':.8,'AP':.9,'original':1.}[arm]
 state={'status':'complete','epoch':1,'best_epoch':1,'best_loss':loss,'best_snapshot':snapshot,'history':[{'epoch':1,'development_cross_entropy':loss}]};write(folder/'state.json',state)
 write(folder/'result.json',{'status':'complete','qa':True,'completed_epochs':1,'best_epoch':1,'development_cross_entropy':loss})
 write(folder/'selection-freeze.json',{'status':'complete','snapshot':snapshot,'best_epoch':1,'config_sha256':sha(folder/'config.json')})
''',str(OUT)],capture_output=True,text=True,timeout=150,env=env)
assert fixture.returncode==0,fixture.stdout+fixture.stderr
# Real SIGTERM at a deterministic between-pass boundary must stop the operation.
boundary=OUT/'between-pass';boundary.mkdir()
process=subprocess.Popen([sys.executable,'-B','-c',r'''import sys,signal,time
from pathlib import Path
sys.path.insert(0,'scripts')
import score_forda_final as final
import run_forda_study as training
out=Path(sys.argv[1])
def stale_handler(*args):pass
def fake_monitor(*args):
 signal.signal(signal.SIGTERM,stale_handler);signal.signal(signal.SIGINT,stale_handler)
 return {'status':'complete'}
training.supervise_study=fake_monitor
def boundary_preflight(*args):
 final.supervise_pass([],out,1)
 (out/'ready').write_text('boundary')
 time.sleep(20)
 (out/'second-pass').write_text('must never start')
final.preflight=boundary_preflight
sys.argv=['score_forda_final.py','preflight','--assessment',str(out),'--qa']
final.main()
''',str(boundary)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
end=time.monotonic()+10
while not (boundary/'ready').exists():
 assert process.poll() is None and time.monotonic()<end
 time.sleep(.02)
process.send_signal(signal.SIGTERM);boundary_log=process.communicate(timeout=10)[0]
assert process.returncode!=0 and not (boundary/'second-pass').exists(),boundary_log
(boundary/'process.log').write_text(boundary_log)
assessment=OUT/'assessment'
# Real detached process with a receipt must block even a superficially complete queue.
detached=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
active=OUT/'study/M/active-process.json'
active.write_text(json.dumps({'supervisor_pid':os.getpid(),'worker_pid':detached.pid,'worker_create_time':psutil.Process(detached.pid).create_time()}))
try:
 call('freeze','--study',OUT/'study','--baseline',OUT/'baseline','--output',OUT/'must-not-freeze-live','--qa',expected=1)
 assert not (OUT/'must-not-freeze-live').exists()
finally:
 detached.terminate();detached.wait(timeout=5);active.unlink()
lock=(ROOT/'outputs/forda-study-training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:call('freeze','--study',OUT/'study','--baseline',OUT/'baseline','--output',OUT/'must-not-freeze-locked','--qa',expected=1)
finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
call('freeze','--study',OUT/'study','--baseline',OUT/'baseline','--output',assessment,'--qa')
manifest=json.loads((assessment/'manifest.json').read_text());assert manifest['candidate']=='M' and manifest['qa'] and len(manifest['models'])==5
call('preflight','--assessment',assessment,'--qa')
# A source/model/data mismatch must fail before consuming the assessment claim.
manifest_path=assessment/'manifest.json';original_manifest=manifest_path.read_bytes()
changed=dict(manifest,candidate='AP');manifest_path.write_text(json.dumps(changed))
call('evaluate','--assessment',assessment,'--qa',expected=1);assert not (assessment/'assessment.claim').exists();manifest_path.write_bytes(original_manifest)
data_path=Path(manifest['data']);original_data=data_path.read_bytes();data_path.write_bytes(b'corrupt')
call('evaluate','--assessment',assessment,'--qa',expected=1);assert not (assessment/'assessment.claim').exists();data_path.write_bytes(original_data)
checkpoint=Path(manifest['models'][0]['checkpoint']);original=checkpoint.read_bytes();checkpoint.write_bytes(b'corrupt')
call('evaluate','--assessment',assessment,'--qa',expected=1);assert not (assessment/'assessment.claim').exists();checkpoint.write_bytes(original)
# Full prediction caches are committed before the deliberately blocked report export.
(assessment/'report.md').mkdir()
call('evaluate','--assessment',assessment,'--qa',expected=1)
for model in manifest['models']:assert (assessment/model['name']/'predictions.npz').exists()
assert (assessment/'assessment.claim').exists()
pass_hashes={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in assessment.glob('*/pass-started.json')}
call('evaluate','--assessment',assessment,'--qa',expected=1)
(assessment/'report.md').rmdir();call('report','--assessment',assessment,'--qa')
metrics=json.loads((assessment/'metrics.json').read_text());assert metrics['candidate']=='M' and metrics['count']==8 and metrics['complete']
assert len(metrics['models'])==6 and len(metrics['contrasts'])==3
by_name={m['name']:m for m in metrics['models']}
assert by_name['M']['correct']==2 and by_name['AP']['correct']==6 and metrics['candidate']=='M'
assert by_name['M']['confusion_matrix']==[[2,0],[6,0]] and by_name['AP']['confusion_matrix']==[[0,2],[0,6]]
expected_p=1/(1+math.exp(-6));expected_ce=-(2*math.log(expected_p)+6*math.log(1-expected_p))/8
assert abs(by_name['M']['cross_entropy']-expected_ce)<1e-5
contrast=next(c for c in metrics['contrasts'] if c['contrast']=='AP−M')
assert contrast['accuracy_difference_pp']==50 and contrast['first_correct_second_wrong']==6 and contrast['first_wrong_second_correct']==2

assert pass_hashes=={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in assessment.glob('*/pass-started.json')}
# Missing cache after a started marker remains ambiguous and must never trigger inference.
cache=assessment/'AP/predictions.npz';original=cache.read_bytes();cache.unlink()
call('evaluate','--assessment',assessment,'--qa','--continue-pending',expected=1);assert not cache.exists()
cache.write_bytes(original)
# Corruption must be visible to cache-only reporting.
cache.write_bytes(b'corrupt');call('report','--assessment',assessment,'--qa',expected=1);cache.write_bytes(original)
call('report','--assessment',assessment,'--qa')
# A genuinely pending continuation: only the first pass is allowed to start initially.
continuation=OUT/'continuation'
call('freeze','--study',OUT/'study','--baseline',OUT/'baseline','--output',continuation,'--qa')
call('preflight','--assessment',continuation,'--qa')
stopper=subprocess.run([sys.executable,'-B','-c',r'''import sys
sys.path.insert(0,'scripts')
import score_forda_final as final
original=final.supervise_pass
def after_first(*args):
 result=original(*args)
 assert result['status']=='complete'
 raise RuntimeError('Intentional QA stop after accounted first cache')
final.supervise_pass=after_first
sys.argv=['score_forda_final.py','evaluate','--assessment',sys.argv[1],'--qa']
final.main()
''',str(continuation)],capture_output=True,text=True,timeout=180,env=env)
assert stopper.returncode!=0 and (continuation/'M/predictions.npz').exists() and not (continuation/'P').exists()
started_hash=hashlib.sha256((continuation/'M/pass-started.json').read_bytes()).hexdigest()
control=continuation/'M/control.json';accounted=control.read_bytes();control.rename(continuation/'M/control-preserved.json')
call('evaluate','--assessment',continuation,'--qa','--continue-pending',expected=1);assert not (continuation/'P').exists()
call('report','--assessment',continuation,'--qa');assert not json.loads((continuation/'metrics.json').read_text())['complete']
control.write_bytes(accounted)
call('evaluate','--assessment',continuation,'--qa','--continue-pending')
assert json.loads((continuation/'metrics.json').read_text())['complete']
assert hashlib.sha256((continuation/'M/pass-started.json').read_bytes()).hexdigest()==started_hash
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'scope':'synthetic QA, real model save/load/inference; no official TEST','checks':['all five serialized checkpoints','preclaim hash checks','full-precision caches before metric report','duplicate claim refusal','cache-only recovery after report failure','ambiguous started pass not repeated','corrupt cache rejected','development candidate remains frozen','between-pass SIGTERM prevents another model pass','detached trainer and held training lock block freeze','known metrics/confusion/paired counts','different final winner never replaces dev candidate','missing accounting permits report but blocks more inference','verified never-started continuation preserves first pass']},indent=2)+'\n')
(OUT/'result.json').write_text(json.dumps({'status':'complete','qa':True,'official_test_scored':False})+'\n')
print(OUT/'e2e-receipt.json')
