"""Real cross-process M/FCN training continuation before new reference fits.
Failures: optimizer/BN/dropout state loss; permutation cursor mismatch;
scheduler and early-stop counters reset; selected checkpoint overwritten;
wrong split/shape, nonfinite updates, duplicate slot, missing resource receipts.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUNNER=ROOT/'scripts/run_forda_reference.py'
assert RUNNER.exists(),'Missing bounded reference trainer'
OUT=ROOT/'outputs'/('forda-reference-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
r=subprocess.run([sys.executable,'-B',str(RUNNER),'--qa','--output',str(OUT)],capture_output=True,text=True,timeout=330)
assert r.returncode==0,r.stdout+r.stderr
result=json.loads((OUT/'result.json').read_text());assert result['status']=='complete' and result['qa'] and not result['official_test_scored']
assert result['reference_resume_agreement'] and set(result['arms'])=={'M','FCN'}
for arm in ['M','FCN']:
 a=np.load(OUT/(arm+'-uninterrupted/final-variables.npz'));b=np.load(OUT/(arm+'-resumed/final-variables.npz'));assert a.files==b.files
 for k in a.files:np.testing.assert_allclose(a[k],b[k],atol=1e-6,rtol=1e-5)
 pa=np.load(OUT/(arm+'-uninterrupted/selected-predictions.npz'));pb=np.load(OUT/(arm+'-resumed/selected-predictions.npz'));np.testing.assert_allclose(pa['probabilities'],pb['probabilities'],atol=1e-6,rtol=1e-5)
 state=json.loads((OUT/(arm+'-resumed/state.json')).read_text());ref=json.loads((OUT/(arm+'-uninterrupted/state.json')).read_text())
 for k in ['epoch','offset','wait','lr_wait','best_epoch','optimizer_steps']:assert state[k]==ref[k],k
 assert len(state['history'])==len(ref['history'])
 for actual,expected in zip(state['history'],ref['history'],strict=True):np.testing.assert_allclose(list(actual.values()),list(expected.values()),atol=1e-6,rtol=1e-5)
 assert state['restoration_verified']
 paused=json.loads((OUT/(arm+'-resumed/pause-receipt.json')).read_text());assert paused['offset']>0 and paused['optimizer_steps']==18 and paused['wait']>0
 if arm=='FCN':
  assert paused['lr_wait']>0 and paused['learning_rate']<.001
  assert result['arms'][arm]['batchnorm_nontrainable_variables']==6
 else:assert result['arms'][arm]['dropout_generators']==1
ledger=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text());assert ledger['active_stage'] is None
assert any(r['output']==str(OUT) and r['status']=='complete' for r in ledger['stage_receipts'])
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['real M and FCN uninterrupted vs mid-epoch cross-process continuation','BatchNorm moving statistics and Adam restored','dropout generator restored','nonzero cursor/early-stop/LR-counter and reduced LR preserved','selected checkpoint and predictions preserved','permutation and optimizer steps identical','shared resource budget charged','official TEST stays closed']},indent=2)+'\n');print(OUT/'e2e-receipt.json')
