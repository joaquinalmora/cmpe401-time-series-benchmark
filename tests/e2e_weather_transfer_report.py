"""Synthetic cached-report E2E before report QA routing implementation."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs'/('weather-transfer-report-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
times=np.arange(1000,dtype=np.int64)*3600*10**9+np.datetime64('2000-01-01','ns').astype(np.int64);truth=np.sin(np.arange(1000)/24)
np.savez_compressed(out/'targets.npz',target_time_ns=times,truth=truth)
files={}
for name,error in [('C1',2.),('B0',3.),('ridge',1.),('persistence',4.),('daily_seasonal',5.)]:
    p=out/('predictions-'+name+'.npz');np.savez_compressed(p,prediction=truth+error,target_time_ns=times);files[name]={'path':str(p),'sha256':sha(p),'count':len(times)}
fp=out/'synthetic-freeze.json';write(fp,{'source_sha256':{},'selected_alpha':10,'bootstrap':{'replicates':2000,'seed':419,'calendar_block_days':14},'qa_synthetic':True})
write(out/'config.json',{'assessment_freeze':str(fp),'assessment_freeze_sha256':sha(fp),'qa':True})
write(out/'result.json',{'status':'complete','stage':'assess','qa':True,'assessment_freeze_sha256':sha(fp),'targets_sha256':sha(out/'targets.npz'),'prediction_files':files})
write(out/'control.json',{'status':'complete','config_sha256':sha(out/'config.json'),'wall_seconds':0.,'peak_tree_rss_bytes':0,'qa_synthetic':True})
r=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/report_weather_transfer.py'),'--output',str(out),'--qa'],capture_output=True,text=True,timeout=30)
assert r.returncode==0,r.stdout+r.stderr
result=json.loads((out/'cached-report/results.json').read_text());assert result['qa_synthetic']
np.testing.assert_allclose(result['primary_C1_minus_ridge_MAE']['interval95'],[1.,1.],atol=1e-12)
assert result['metrics_celsius']['C1']['mae']==2. and result['metrics_celsius']['ridge']['mae']==1.
assert (out/'cached-report/monthly-mae.png').exists()
write(out/'e2e-receipt.json',{'passed':True,'synthetic_only':True,'known_MAE_and_block_interval':True,'figure_exists':True});print(out/'e2e-receipt.json')
