"""Real MiniRocket CLI with two serial processes and development perturbation.
Failures: wrong time/channel axes, dev leakage, nondeterministic seeded kernels,
nonfinite constant features, chunk mismatch, lost class order/model export,
unsafe overwrite, duplicate compute ownership, missing cumulative charge.
"""
from datetime import datetime,timezone
from pathlib import Path
import fcntl,json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUNNER=ROOT/'scripts/run_forda_minirocket.py'
assert RUNNER.exists(),'Missing bounded MiniRocket runner'
OUT=ROOT/'outputs'/('forda-minirocket-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
cmd=[sys.executable,'-B',str(RUNNER),'--qa','--output',str(OUT)]
lock=(ROOT.parent/'outputs/phase2-pilots-20261015/compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=20);assert r.returncode!=0 and not OUT.exists()
finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
r=subprocess.run(cmd,capture_output=True,text=True,timeout=320);assert r.returncode==0,r.stdout+r.stderr
result=json.loads((OUT/'result.json').read_text());assert result['status']=='complete' and result['qa'] and not result['official_test_scored']
assert len(result['parts'])==2 and result['same_seed_training_parameters_match'] and result['same_seed_probe_margins_match']
a=np.load(OUT/'first/fitted-arrays.npz');b=np.load(OUT/'changed-development/fitted-arrays.npz')
assert a.files==b.files
for key in a.files:np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=1e-10)
for part in result['parts']:
 assert part['features']==9996 and part['train_shape']==[48,1,500]
 assert part['threads']==2 and part['reload_verified'] and part['chunk_verified'] and part['constant_probe_finite']
 assert part['class_order']==[0,1] and part['synthetic_holdout_accuracy']>=.9
 pred=np.load(OUT/part['part']/'predictions.npz');assert len(pred['prediction'])==16 and np.isfinite(pred['margin']).all()
assert result['parts'][0]['training_input_sha256']==result['parts'][1]['training_input_sha256']
assert result['parts'][0]['development_input_sha256']!=result['parts'][1]['development_input_sha256']
ledger=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text());assert ledger['active_stage'] is None
assert any(e['output']==str(OUT) and e['status']=='complete' for e in ledger['stage_receipts'])
r=subprocess.run(cmd,capture_output=True,text=True,timeout=20);assert r.returncode!=0
receipt={'passed':True,'output':str(OUT),'checks':['two serial real fits with seeded MiniRocket','known synthetic frequency classification','development perturbation leaves all fitted arrays and selected alpha unchanged','same-seed cross-process probe predictions','9996finite features and constant-series probe','chunked transform agreement','saved model reload and class order','compute lock and output refusal','cumulative time charged','official TEST never opened']}
(OUT/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(OUT/'e2e-receipt.json')
