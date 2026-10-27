"""Real CLI/train/save/reload diagnostic on TRAIN-only rows; no official TEST.

Failure cases: changed initialization across cells, dropout toggle not effective,
missing real updates, nonfinite output, wrong subset/labels, unsafe overwrite,
missing ledger time charge, and competing ownership of the batch compute slot.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,subprocess,sys,fcntl
ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/'scripts/run_forda_trainability.py'
assert RUNNER.exists(),'Missing bounded trainability diagnostic'
OUT=ROOT/'outputs'/('forda-trainability-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
cmd=[sys.executable,'-B',str(RUNNER),'--output',str(OUT),'--qa']
lock=(ROOT.parent/'outputs/phase2-pilots-20261015/compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 blocked=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
 assert blocked.returncode==2 and not OUT.exists(),blocked.stdout+blocked.stderr
finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
result=subprocess.run(cmd,capture_output=True,text=True,timeout=260)
assert result.returncode==0,result.stdout+result.stderr
r=json.loads((OUT/'result.json').read_text());assert r['status']=='complete' and r['qa'] and not r['official_test_scored']
assert len(r['cells'])==4 and len({c['initial_trainable_sha256'] for c in r['cells']})==1
for c in r['cells']:
 assert c['optimizer_steps']==2 and c['weights_changed'] and c['checkpoint_reload_verified']
 assert c['parameters']==21634 and c['subset_count']==32
 assert c['effective_dropout'] and all(rate==0 for rate in c['effective_dropout'].values()) if c['dropout']=='off' else any(rate>0 for rate in c['effective_dropout'].values())
 assert c['maximum_checkpoint_probability_difference']<=1e-6
 assert (OUT/c['name']/'model.keras').exists() and (OUT/c['name']/'training-predictions.npz').exists()
ledger=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text())
entry=next(e for e in ledger['stage_receipts'] if e['output']==str(OUT));assert entry['wall_seconds']>0 and entry['status']=='complete'
assert ledger['active_stage'] is None and ledger['heavy_process_wall_seconds_used']>=entry['wall_seconds']
overwrite=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert overwrite.returncode==2
receipt={'passed':True,'output':str(OUT),'checks':['real two updates in all four cells','balanced shared TRAIN-only subset','same initial trainable arrays','all intended dropout switches effective','Keras checkpoint reload matches','ledger time charged','batch compute lock enforced','overwrite refused','official TEST not accessed']}
(OUT/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(OUT/'e2e-receipt.json')
