"""Subprocess budget, finalization failure and actual parent-SIGTERM recovery."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess,sys,time,signal,psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_forda_study import supervise_study
p=argparse.ArgumentParser();p.add_argument('--budget-only',action='store_true');args=p.parse_args()
out=ROOT/'outputs'/('forda-study-recovery-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir()
budget=out/'budget';budget.mkdir()
control=supervise_study([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)'],budget,1)
assert control['wall_seconds']<=1.5,control
assert control['termination_reason']=='timeout'
if args.budget_only:print('budget passed');raise SystemExit(0)
runner=ROOT/'scripts/run_forda_study.py'
def run(name,*extra,expected=0):
 folder=out/name;cmd=[sys.executable,'-B',str(runner),'--output',str(folder),'--qa','--arm','M','--epochs','2','--seconds','150',*extra]
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
 assert result.returncode==expected,result.stdout+result.stderr
 return folder
failed=out/'finalization'
cmd=[sys.executable,'-B',str(runner),'--output',str(failed),'--qa','--arm','M','--epochs','2','--seconds','150']
with (out/'finalization-parent.log').open('w') as log:
 proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 end=time.monotonic()+15
 while not (failed/'config.json').exists():
  assert proc.poll() is None and time.monotonic()<end
  time.sleep(.01)
 # Deliberate local output failure after training; the fixture owns this empty directory.
 (failed/'development-predictions.npz').mkdir()
 proc.wait(timeout=180);assert proc.returncode==1
s=json.loads((failed/'state.json').read_text());assert s['status']=='finalizing' and s['optimizer_steps']==6
assert not (failed/'selection-freeze.json').exists()
run('finalization','--resume',expected=2)
(failed/'development-predictions.npz').rmdir()
run('finalization','--resume','--finalize-only')
s=json.loads((failed/'state.json').read_text());assert s['status']=='complete' and s['optimizer_steps']==6
assert json.loads((failed/'result.json').read_text())['checkpoint_restoration_verified']
folder=out/'parent-signal';cmd=[sys.executable,'-B',str(runner),'--output',str(folder),'--qa','--arm','AP','--epochs','2','--seconds','150']
with (out/'signal-parent.log').open('w') as log:
 proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 end=time.monotonic()+15
 while not (folder/'active-process.json').exists():
  assert proc.poll() is None and time.monotonic()<end
  time.sleep(.02)
 time.sleep(.5);proc.send_signal(signal.SIGTERM);proc.wait(timeout=25)
 assert proc.returncode==0
control=json.loads((folder/'control.json').read_text());assert control['termination_reason']=='parent_signal' and control['wall_seconds']>0
s=json.loads((folder/'state.json').read_text());assert s['status']=='paused'
active=json.loads((folder/'active-process.json').read_text())
try:child=psutil.Process(active['worker_pid']);assert not child.is_running() or child.status()==psutil.STATUS_ZOMBIE or abs(child.create_time()-active['worker_create_time'])>.01
except psutil.NoSuchProcess:pass
result=subprocess.run(cmd+['--resume'],capture_output=True,text=True);assert result.returncode==2
result=subprocess.run(cmd+['--resume','--resume-interrupted'],capture_output=True,text=True,timeout=180);assert result.returncode==0,result.stdout+result.stderr
receipt={'passed':True,'checks':['termination grace fits hard budget','finalization failure remains resumable without repeated updates','unsafe automatic resume rejected','parent SIGTERM saves checkpoint and runtime receipt','owned child exited','explicit interrupted continuation verified']}
(out/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(out/'e2e-receipt.json')
