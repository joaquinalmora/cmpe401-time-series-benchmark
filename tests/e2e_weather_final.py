"""Verify frozen-model evaluation on known development results before final scoring."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
suite=ROOT/'outputs/weather-experiments-20261003T034110177251Z'
out=ROOT/'outputs'/('weather-final-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
runner=ROOT/'scripts/run_course_stage.py'
assert runner.is_file(), 'Missing bounded final-evaluation runner'
cmd=[sys.executable,'-B',str(runner),'weather','--output',str(out),'--qa']
subprocess.run(cmd,check=True,timeout=320)
r=json.loads((out/'result.json').read_text())
assert r['status']=='complete' and r['split']=='development' and r['qa']
assert r['frozen_selected_variant']=='C1' and r['target_count']==8396
assert r['models_updated'] is False and r['checkpoints_unchanged']
for variant in ('B0','C1','C2','C3'):
 old=json.loads((suite/variant/'result.json').read_text())
 for metric in ('mae_celsius','rmse_celsius','normalized_mse'):
  np.testing.assert_allclose(r['metrics'][variant][metric],old['development_metrics'][metric],rtol=0,atol=1e-5)
 p=np.load(out/(variant+'-predictions.npz'))
 assert len(p['target_time_ns'])==8396
 assert np.all(p['target_time_ns'].astype('datetime64[ns]') < np.datetime64('2015-01-01'))
assert subprocess.run(cmd,capture_output=True,timeout=10).returncode != 0
receipt={'passed':True,'output':str(out),'command':cmd,'checks':['four frozen models reproduce saved development metrics','shared target dates','checkpoints unchanged','no model updates','fresh outputs required','no final scoring in QA']}
(out/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
