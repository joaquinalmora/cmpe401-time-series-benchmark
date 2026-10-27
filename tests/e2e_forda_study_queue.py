"""Real subprocess queue sequencing, failure-stop, budget and interruption receipts."""
from pathlib import Path
from datetime import datetime,timezone
import subprocess,sys,json,time,signal,hashlib,psutil,os
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'scripts/run_forda_study_queue.py'
assert QUEUE.exists(),'Missing bounded study queue'
OUT=ROOT/'outputs'/('forda-study-queue-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));OUT.mkdir()
fake=OUT/'fake.py'
fake.write_text("""from pathlib import Path
import argparse,json,time,signal,subprocess,sys,psutil
p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--arm');p.add_argument('--resume',action='store_true');a,_=p.parse_known_args();a.output.mkdir(exist_ok=True)
mode=(a.output.parent/'mode.txt').read_text()
def write(status,reason=None,wall=1):
 (a.output/'result.json').write_text(json.dumps({'status':status,'reason':reason,'termination_reason':None,'returncode':0}))
 (a.output/'control.json').write_text(json.dumps({'wall_seconds':wall}))
if mode=='detached':
 child=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'],start_new_session=True)
 (a.output/'detached.json').write_text(json.dumps({'pid':child.pid,'created':psutil.Process(child.pid).create_time()}))
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 (a.output/'started').write_text('yes')
 time.sleep(60)
if mode=='signal':
 def stop(*args):write('paused','signal');raise SystemExit(0)
 signal.signal(signal.SIGTERM,stop)
 (a.output/'started').write_text('yes')
 time.sleep(15)
if mode=='failure' and a.arm=='P':write('incomplete','worker_error');raise SystemExit(7)
if mode=='pause' and a.arm=='M' and not a.resume:write('paused','session_window')
else:write('complete',wall=60 if mode=='budget' else 1)
""")
def make(name,mode):
 out=OUT/name;out.mkdir();(out/'mode.txt').write_text(mode)
 plan={'qa':True,'output_root':str(out),'arms':['M','P','A','AP'],'aggregate_seconds':120 if mode=='budget' else 300,'runner_sha256':'qa-fixture','queue_sha256':'qa-fixture'}
 path=out/'plan.json';path.write_text(json.dumps(plan));return out,path
checks=[]
for name,mode,expected in [('normal','pause',0),('failure','failure',1),('budget','budget',1)]:
 out,plan=make(name,mode)
 result=subprocess.run([sys.executable,'-B',str(QUEUE),'--qa','--plan',str(plan),'--runner',str(fake)],capture_output=True,text=True,timeout=30)
 assert result.returncode==expected,result.stdout+result.stderr
 state=json.loads((out/'queue-state.json').read_text())
 if name=='normal':assert state['status']=='complete' and (out/'AP/result.json').exists()
 else:assert state['status'] in ('failed','budget_exhausted') and not (out/'A').exists()
 checks.append(name)
out,plan=make('signal','signal');cmd=[sys.executable,'-B',str(QUEUE),'--qa','--plan',str(plan),'--runner',str(fake)]
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
end=time.monotonic()+10
while not (out/'M/started').exists():
 assert proc.poll() is None and time.monotonic()<end
 time.sleep(.02)
# A second queue cannot own this family while the first worker is active.
other=subprocess.run(cmd,capture_output=True,text=True,timeout=5);assert other.returncode==2 and 'owns' in other.stderr
proc.send_signal(signal.SIGTERM);text=proc.communicate(timeout=20)[0]
assert proc.returncode==0,text
state=json.loads((out/'queue-state.json').read_text());assert state['status']=='paused' and not (out/'P').exists()
assert json.loads((out/'M/result.json').read_text())['reason']=='signal'
checks.extend(['duplicate queue lock','graceful parent interruption stops before next arm'])
# An unresponsive supervisor with a detached worker must never leave a clean pause.
out,plan=make('detached','detached');data=json.loads(plan.read_text());data['qa_stop_grace_seconds']=2;plan.write_text(json.dumps(data))
cmd=[sys.executable,'-B',str(QUEUE),'--qa','--plan',str(plan),'--runner',str(fake)]
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);end=time.monotonic()+10
while not (out/'M/started').exists():
 assert proc.poll() is None and time.monotonic()<end
 time.sleep(.02)
owned=json.loads((out/'M/detached.json').read_text())
try:
 proc.send_signal(signal.SIGTERM);text=proc.communicate(timeout=30)[0]
 state=json.loads((out/'queue-state.json').read_text())
 assert proc.returncode==1 and state['status']=='failed',state
 try:child=psutil.Process(owned['pid']);assert not child.is_running() or child.status()==psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
finally:
 try:
  child=psutil.Process(owned['pid'])
  if abs(child.create_time()-owned['created'])<.01 and child.status()!=psutil.STATUS_ZOMBIE:os.killpg(child.pid,signal.SIGKILL)
 except psutil.NoSuchProcess:pass
checks.append('detached worker cleaned and forced stop not labelled clean pause')
# A resumed queue must not launch when shutdown allowance cannot fit.
for name,change in [('near-cap',False),('changed-plan',True)]:
 out,plan=make(name,'pause');original_hash=hashlib.sha256(plan.read_bytes()).hexdigest()
 state={'status':'paused','accounted_wall_seconds':290 if not change else 0,'plan_sha256':original_hash}
 (out/'queue-state.json').write_text(json.dumps(state))
 if change:
  data=json.loads(plan.read_text());data['aggregate_seconds']=299;plan.write_text(json.dumps(data))
 result=subprocess.run([sys.executable,'-B',str(QUEUE),'--qa','--resume','--plan',str(plan),'--runner',str(fake)],capture_output=True,text=True,timeout=30)
 assert result.returncode==(2 if change else 1),result.stdout+result.stderr
 saved=json.loads((out/'queue-state.json').read_text());assert not saved.get('active_supervisor_pid')
 if change:assert saved['plan_sha256']==original_hash
 checks.append(name)
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':checks},indent=2)+'\n')
print(OUT/'e2e-receipt.json')
