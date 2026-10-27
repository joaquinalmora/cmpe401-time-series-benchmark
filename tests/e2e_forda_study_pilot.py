"""Public pilot QA: real two-step updates, local TRAIN-only development, reload checks."""
import datetime as dt,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];script=ROOT/'scripts/benchmark_forda_study.py'
assert script.exists(),'Missing bounded study pilot'
out=ROOT/'outputs'/('forda-study-pilot-qa-'+dt.datetime.now().strftime('%Y%m%dT%H%M%S%f'))
subprocess.run([sys.executable,'-B',str(script),'--qa','--output',str(out)],check=True,timeout=1250)
receipt=json.loads((out/'receipt.json').read_text());assert receipt['status']=='complete',receipt
assert len(receipt['arms'])==4
for arm in ('M','P','A','AP'):
 report=json.loads((out/arm/'result.json').read_text())
 assert report['status']=='complete' and report['qa']
 assert report['optimizer_steps']==2 and report['training_rows']==16 and report['development_rows']==16
 assert report['finite_losses'] and report['changed_trainable_weights'] and report['reload_predictions_match'] and report['reload_optimizer_steps_match']
 assert report['threads']==2 and report['parameters']>0
 assert 'accuracy' not in report and 'winner' not in report
assert not (ROOT/'data/forda/FordA_TEST.tsv').resolve().as_posix() in (out/'freeze.json').read_text()
# Existing output is rejected before any second worker can start.
r=subprocess.run([sys.executable,'-B',str(script),'--qa','--output',str(out)],capture_output=True,text=True)
assert r.returncode and 'existing output' in r.stderr
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['four sequential real QA arms','two optimizer updates per arm','16 TRAIN-only development examples','weights change','finite losses/output','save/reload predictions and Adam iteration','two threads','fresh evidence guard','no pilot accuracy or model winner']},indent=2))
print(out/'e2e-receipt.json')
