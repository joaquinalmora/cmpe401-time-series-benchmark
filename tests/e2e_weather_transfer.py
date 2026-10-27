"""Real-process frozen transfer E2E, written before implementation.
Failure modes: ridge intercept penalty/feature order/selection leak; seasonal wrong
horizon; target misalignment; context change; repeat final claim; broken batch
inference/checkpoint; hourlyIID bootstrap or collapsing missing calendar hours.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];runner=ROOT/'scripts/run_weather_transfer.py'
assert runner.exists(),'Missing supervised weather transfer runner'
out=ROOT/'outputs'/('weather-transfer-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
r=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(runner),'--stage','qa','--output',str(out)],capture_output=True,text=True,timeout=150)
assert r.returncode==0,r.stdout+r.stderr
result=json.loads((out/'result.json').read_text());control=json.loads((out/'control.json').read_text())
assert control['status']=='complete' and control['limits']['cpu_threads']==2 and control['limits']['memory_bytes']==3000000000
for key in ['ridge_matches_augmented_lstsq','ridge_intercept_unpenalized','ridge_no_assessment_access','lags_and_seasonal_verified','calendar_blocks_preserve_gaps','frozen_models_batch_agreement','checkpoint_hashes_verified','claim_duplicate_rejected','cached_predictions_reload','source_change_rejected']:
    assert result[key],key
assert result['qa'] and result['new_period_predictions']==0
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':result,'control_wall_seconds':control['wall_seconds']},indent=2)+'\n');print(out/'e2e-receipt.json')
