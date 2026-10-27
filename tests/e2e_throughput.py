"""Bounded CPU pilot runner; no final-test scoring or full training."""
import argparse, hashlib, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--model',choices=['transformer','lstm'],required=True);p.add_argument('--protocol',type=Path,required=True);args=p.parse_args()
out=ROOT/'outputs'/('throughput-'+args.model+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir()
with (out/'run.log').open('w') as log:
 subprocess.run([sys.executable,'-B',str(ROOT/'scripts/throughput.py'),'--model',args.model,'--protocol',str(args.protocol),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
r=json.loads((out/'result.json').read_text())
assert r['optimizer_steps']>=8 and r['weights_changed'] and r['finite_loss']
assert r['model']==args.model and r['official_test_scored'] is False
assert len(r['steady_batch_seconds'])>=5 and r['train_seconds']<210
assert r['cpu_threads']==2 and r['device']=='CPU'
assert np.isfinite(r['steady_batch_seconds']).all()
receipt={'passed':True,'output':str(out),'result_sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest()}
(out/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
