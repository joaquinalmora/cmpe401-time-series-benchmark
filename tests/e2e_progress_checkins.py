"""Real process check-in loop: deadlines, duplicates, stop and queue failure.
No model work or real Codex messages in this E2E.
"""
from pathlib import Path
import json,subprocess,sys,tempfile,time,os
ROOT=Path(__file__).resolve().parents[2];RUNNER=ROOT/'progress_checkins.py'
assert RUNNER.exists(),'Missing local check-in monitor'
with tempfile.TemporaryDirectory(prefix='cmpe401-checkins-') as temp:
 base=Path(temp);fake=base/'fake-codex';calls=base/'calls'
 fake.write_text('#!'+sys.executable+'\nimport pathlib,sys\np=pathlib.Path('+repr(str(calls))+')\nwith p.open("a") as f:f.write("queued\\n")\nraise SystemExit(0)\n');fake.chmod(0o755)
 def command(out,seconds=1):return [sys.executable,'-B',str(RUNNER),'--output',str(out),'--thread','test-thread','--codex',str(fake),'--until',str(time.time()+seconds),'--interval','.15','--qa']
 out=base/'normal';p=subprocess.Popen(command(out,.75),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 for _ in range(100):
  if (out/'state.json').exists():break
  time.sleep(.01)
 duplicate=subprocess.run(command(out),capture_output=True,text=True);assert duplicate.returncode!=0,'Duplicate accepted'
 stdout,stderr=p.communicate(timeout=5);assert p.returncode==0,stdout+stderr
 r=json.loads((out/'state.json').read_text());assert r['status']=='ended' and r['reason']=='deadline' and r['queued_count']>=2
 out=base/'stop';p=subprocess.Popen(command(out,5),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 for _ in range(100):
  if (out/'state.json').exists():break
  time.sleep(.01)
 (out/'STOP').touch();p.communicate(timeout=5);assert p.returncode==0
 assert json.loads((out/'state.json').read_text())['reason']=='stop_file'
 fake.write_text('#!'+sys.executable+'\nraise SystemExit(3)\n');out=base/'failed'
 r=subprocess.run(command(out),capture_output=True,text=True,timeout=5);assert r.returncode!=0
 state=json.loads((out/'state.json').read_text());assert state['reason']=='queue_failed' and state['queued_count']==0
receipt=ROOT/'time-series-benchmark/reports/progress-checkins-e2e.json';receipt.write_text(json.dumps({'passed':True,'checks':['real subprocess timed repeats and deadline','nonblocking duplicate lock','stop sentinel','queue failure ends without retry loop','no models or actual messages']},indent=2)+'\n');print(receipt)
