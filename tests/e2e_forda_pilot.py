"""Actual FordA pilot path: updates, saved optimizer/model and matching predictions."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs'/('forda-pilot-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
runner=ROOT/'scripts/run_forda_pilot.py'
assert runner.is_file(), 'Missing bounded FordA epoch pilot'
cmd=[sys.executable,'-B',str(runner),'--output',str(out),'--qa']
subprocess.run(cmd,check=True,timeout=140)
r=json.loads((out/'result.json').read_text())
assert r['status']=='complete' and r['qa'] and r['completed_epochs']==1
assert r['optimizer_steps']==2 and r['examples_processed']==16
assert r['weights_changed'] and r['reload_predictions_match']
assert r['reloaded_optimizer_steps']==2 and r['official_test_scored'] is False
assert r['validation_count']==16 and 0<=r['development_accuracy']<=1
pred=np.load(out/'development-predictions.npz')
assert np.isfinite(pred['probabilities']).all()
np.testing.assert_allclose(pred['probabilities'].sum(axis=1),1,atol=1e-6)
ids=np.load(out/'split-indices.npz')
assert not set(ids['train'])&set(ids['validation'])
assert subprocess.run(cmd,capture_output=True,timeout=10).returncode != 0
receipt={'passed':True,'output':str(out),'command':cmd,'checks':['pinned architecture makes actual updates','one epoch limit','optimizer state restored','reload predictions identical','finite normalized probabilities','TRAIN-only disjoint split','official TEST not scored','outputs cannot be overwritten']}
(out/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
