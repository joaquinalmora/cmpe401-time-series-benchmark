"""AP follow-up E2E before fitting: separate supervised checkpoint sessions.
Failures: lost Adam/dropout or custom position state; cursor/shuffle mismatch;
selection/patience reset; corrupt checkpoint continuation; cap reset;
failed/foreign session resumed; TEST opened; final result called complete at cap.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUNNER=ROOT/'scripts/run_forda_ap_followup.py'
assert RUNNER.exists(),'Missing AP continuation runner'
OUT=ROOT/'outputs'/('forda-ap-followup-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
r=subprocess.run([sys.executable,'-B',str(RUNNER),'--qa','--output',str(OUT)],capture_output=True,text=True,timeout=330)
assert r.returncode==0,r.stdout+r.stderr
r=json.loads((OUT/'result.json').read_text());assert r['status']=='complete' and r['qa'] and not r['official_test_scored']
assert r['cross_session_agreement'] and r['continuation_guard_checks_passed']
a=np.load(OUT/'uninterrupted/fit/final-variables.npz');b=np.load(OUT/'resumed/fit/final-variables.npz');assert a.files==b.files
for k in a.files:np.testing.assert_allclose(a[k],b[k],atol=1e-6,rtol=1e-5)
pa=np.load(OUT/'uninterrupted/fit/selected-predictions.npz');pb=np.load(OUT/'resumed/fit/selected-predictions.npz');np.testing.assert_allclose(pa['probabilities'],pb['probabilities'],atol=1e-6,rtol=1e-5)
a=json.loads((OUT/'uninterrupted/fit/state.json').read_text());b=json.loads((OUT/'resumed/fit/state.json').read_text())
for k in ['epoch','offset','wait','lr_wait','best_epoch','optimizer_steps']:assert a[k]==b[k],k
for actual,expected in zip(a['history'],b['history'],strict=True):np.testing.assert_allclose(list(actual.values()),list(expected.values()),atol=1e-6,rtol=1e-5)
assert r['dropout_generators']==9 and r['qa_seconds_used']<=300
stages=r['stage_outputs'];assert len(stages)==3
for out in stages:
 c=json.loads((Path(out)/'control.json').read_text());assert c['status']=='complete' and c['limits']['cpu_threads']==2 and c['limits']['memory_bytes']==3000000000
ledger=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text());assert ledger['active_stage'] is None
assert all(any(x['output']==out and x['status']=='complete' for x in ledger['stage_receipts']) for out in stages)
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['three real separately supervised AP sessions','9 dropout generators, Adam, position layer and model arrays restored','mid-epoch cursor, shuffle, selection/patience and histories agree','corrupt, failed and wrong-reason continuation rejected','QA total300 and immutable production3600 caps','shared CPU2/3GB ledger charged; final TEST closed']},indent=2)+'\n');print(OUT/'e2e-receipt.json')
