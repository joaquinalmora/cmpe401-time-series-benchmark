"""Offline E2E: derive the actual dataset protocol and retain verifiable checks."""
import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs'/('protocol-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
subprocess.run([sys.executable,str(ROOT/'scripts/prepare_protocol.py'),'--output',str(out)],check=True,timeout=120)
r=json.loads((out/'protocol.json').read_text()); a=np.load(out/'protocol-data.npz')
t=a['time_ns']; x=a['weather_features']; mean=a['mean']; std=a['std']
assert np.all(np.diff(t)==3600*10**9)
assert not np.any(x==-9999)
train_end=np.datetime64('2014-01-01','ns').astype('int64');test_start=np.datetime64('2015-01-01','ns').astype('int64')
np.testing.assert_allclose(mean,np.nanmean(x[t<train_end],axis=0),rtol=1e-6)
np.testing.assert_allclose(std,np.nanstd(x[t<train_end],axis=0),rtol=1e-6)
assert (std>0).all()
sets=[]
for name in ['train','validation','test']:
 anchors=a['weather_'+name]; assert len(anchors)>100
 targets=t[anchors+12]; sets.append(set(targets.tolist()))
 assert np.all(t[anchors+12]-t[anchors]==12*3600*10**9)
 if name=='train': assert np.all(targets<train_end)
 elif name=='validation': assert np.all((targets>=train_end)&(targets<test_start))
 else: assert np.all(targets>=test_start)
 for context in [72,120,168]:
  for ids in np.array_split(anchors,30):
   windows=x[ids[:,None]+np.arange(-context+1,1)]
   assert np.isfinite(windows).all()
  assert np.isfinite(x[anchors+12,1]).all()
assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
ftrain=a['forda_train'];fval=a['forda_validation']
assert not set(ftrain)&set(fval)
assert sorted(np.r_[ftrain,fval].tolist())==list(range(3601))
assert r['official_test_scored'] is False and r['raw_data_modified'] is False
for row in json.loads((ROOT/'reports/data-audit.json').read_text())['files']:
 assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
for row in r['notebooks']:
 original=json.loads((ROOT/row['original']).read_text());local=json.loads((ROOT/row['local']).read_text())
 for i,(c,d) in enumerate(zip(original['cells'],local['cells'])):
  if i not in row['modified_cells']: assert c==d
receipt={'passed':True,'output':str(out),'checks':['raw hashes unchanged','hourly grid','sentinels excluded','train-only normalization','all context windows finite','12-hour horizon','disjoint target splits','complete disjoint FordA split','notebook non-loader cells unchanged'],'derivative_sha256':hashlib.sha256((out/'protocol-data.npz').read_bytes()).hexdigest()}
(out/'e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
