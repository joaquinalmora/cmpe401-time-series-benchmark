"""Cached-analysis E2E, no model calls.

Failure cases: wrong selected epoch/CE, corrupt checkpoint, nonfinite predictions,
changed row identities, incomplete runs mislabelled complete, and overwriting evidence.
The fixture is explicitly QA and cannot be reported as task performance.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, subprocess, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/analyze_forda_study.py'
assert SCRIPT.exists(),'Missing independent study analyzer'
OUT=ROOT/'outputs'/('forda-study-analysis-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));OUT.mkdir()
study=OUT/'study';study.mkdir()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ids=np.array([1,3,5,7]);labels=np.array([0,1,0,1]);prob=np.array([[.8,.2],[.3,.7],[.6,.4],[.4,.6]],dtype=np.float32)
np.savez(study/'qa-truth.npz',ids=ids,labels=labels,training_labels=[0,0,0,1])
ce=float(np.mean(-np.log(prob[np.arange(4),labels])))
write(study/'plan.json',{'qa':True,'arms':['M','P','A','AP'],'epochs':2,'seed':401})
write(study/'queue-state.json',{'status':'complete','accounted_wall_seconds':4,'completed_arms':['M','P','A','AP']})
for arm in ['M','P','A','AP']:
 folder=study/arm;folder.mkdir();(folder/'best.keras').write_bytes(b'QA checkpoint identity only');(folder/'best.npz').write_bytes(b'QA state identity only')
 config={'qa':True,'arm':arm,'plan_sha256':sha(study/'plan.json')};write(folder/'config.json',config)
 snapshot={'checkpoint_file':'best.keras','checkpoint_sha256':sha(folder/'best.keras'),'variables_file':'best.npz','variables_sha256':sha(folder/'best.npz')}
 history=[{'epoch':1,'training_cross_entropy':.7,'development_cross_entropy':ce,'development_accuracy':1.}, {'epoch':2,'training_cross_entropy':.6,'development_cross_entropy':ce+.1,'development_accuracy':.75}]
 write(folder/'state.json',{'status':'complete','epoch':2,'offset':0,'history':history,'best_epoch':1,'best_loss':ce,'best_snapshot':snapshot})
 write(folder/'result.json',{'status':'complete','qa':True,'official_test_scored':False,'arm':arm,'parameters':10,'completed_epochs':2,'best_epoch':1,'development_cross_entropy':ce,'development_accuracy':1.,'history':history,'wall_seconds':1,'peak_tree_rss_bytes':100,'early_stopped':False})
 write(folder/'selection-freeze.json',{'status':'complete','best_epoch':1,'best_development_cross_entropy':ce,'snapshot':snapshot,'config_sha256':sha(folder/'config.json')})
 np.savez(folder/'development-predictions.npz',original_train_row=ids,labels=labels,probabilities=prob)
def run(name,expected=0):
 p=subprocess.run([sys.executable,'-B',str(SCRIPT),'--study',str(study),'--output',str(OUT/name),'--qa'],capture_output=True,text=True,timeout=30)
 assert (p.returncode==0)==(expected==0),p.stdout+p.stderr
 return OUT/name
report=run('good');r=json.loads((report/'verification.json').read_text());assert r['passed'] and r['qa'] and len(r['arms'])==4
assert all(a['accuracy']==a['balanced_accuracy']==1 for a in r['arms']) and r['majority_accuracy']==.5
assert (report/'learning-curves.png').exists() and (report/'report.md').exists()
run('good',1)
folder=study/'AP';state=json.loads((folder/'state.json').read_text());state['best_epoch']=2;write(folder/'state.json',state);run('bad-selection',1);state['best_epoch']=1;write(folder/'state.json',state)
(folder/'best.keras').write_bytes(b'corrupt');run('bad-checkpoint',1);(folder/'best.keras').write_bytes(b'QA checkpoint identity only')
bad=prob.copy();bad[0,0]=np.nan;np.savez(folder/'development-predictions.npz',original_train_row=ids,labels=labels,probabilities=bad);run('nonfinite',1)
np.savez(folder/'development-predictions.npz',original_train_row=ids+1,labels=labels,probabilities=prob);run('changed-rows',1)
np.savez(folder/'development-predictions.npz',original_train_row=ids,labels=labels,probabilities=prob)
state['status']='paused';state['epoch']=1;state['history']=state['history'][:1];write(folder/'state.json',state)
write(folder/'result.json',{'status':'incomplete','reason':'resource_stop'});write(study/'queue-state.json',{'status':'budget_exhausted','accounted_wall_seconds':4})
partial=run('partial');r=json.loads((partial/'verification.json').read_text());a=next(a for a in r['arms'] if a['arm']=='AP');assert a['status']=='partial' and 'accuracy' not in a
write(OUT/'e2e-receipt.json',{'passed':True,'checks':['known probability metrics and figures','no overwrite','selection independently checked','checkpoint hash enforced','nonfinite rejected','row identities enforced','partial excludes stale final predictions'],'analyzer_sha256':sha(SCRIPT)})
print(OUT/'e2e-receipt.json')
