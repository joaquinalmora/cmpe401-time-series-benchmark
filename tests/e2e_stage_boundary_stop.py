"""Real supervisor finalization signal must prevent a following AP session.
Failure: supervisor-local interrupted flag hides a stop from the outer sequence.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,os,signal,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if '--worker' in sys.argv:
    out=Path(sys.argv[sys.argv.index('--output')+1]);(out/'result.json').write_text(json.dumps({'status':'complete'}));raise SystemExit(0)
if '--driver' in sys.argv:
    sys.path.insert(0,str(ROOT.parent));import research_stage as stage
    out=Path(sys.argv[sys.argv.index('--output')+1]);stopped=False;original=stage.atomic_json
    def outer_stop(*args):
        global stopped
        stopped=True
    def ending(path,value):
        original(path,value)
        if path==out/'control.json':os.kill(os.getpid(),signal.SIGTERM)
    stage.atomic_json=ending
    r=stage.run_stage(out,{'worker_script':str(Path(__file__).resolve()),'qa':True,'source_sha256':{str(Path(__file__).resolve()):stage.sha(__file__)}},60,ROOT/'.venv/bin/python',on_stop=outer_stop)
    assert r['status']=='complete' and stopped,'Boundary stop did not reach sequence owner'
    (out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'real_signal_after_child_exit':True,'following_session_prevented':stopped},indent=2)+'\n');raise SystemExit(0)
out=ROOT/'outputs'/('stage-boundary-stop-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
r=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--driver','--output',str(out)],capture_output=True,text=True,timeout=70)
assert r.returncode==0,r.stdout+r.stderr
assert json.loads((out/'e2e-receipt.json').read_text())['following_session_prevented'];print(out/'e2e-receipt.json')
