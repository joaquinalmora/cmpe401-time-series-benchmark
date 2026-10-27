"""E2E before hardening: refuse changed features/split with identical IDs/labels.
Also refuse a completed run whose frozen input binding conflicts with the audit.
The fixture has no models or real data; pending-report behavior is intentional.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,os,shutil,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'scripts/report_forda_references.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with TemporaryDirectory(prefix='cmpe401-reference-inputs-') as tmp:
 base=Path(tmp)
 def project(name):
  course=base/name;p=course/'time-series-benchmark'
  for folder in ['scripts','data/forda','reports','outputs/protocol-20260926T181423583378Z']:(p/folder).mkdir(parents=True,exist_ok=True)
  shutil.copy2(SCRIPT,p/'scripts/report_forda_references.py')
  raw=p/'data/forda/FordA_TRAIN.tsv';raw.write_text(''.join(f'{1 if i%2 else -1}\t{i/3601}\n' for i in range(3601)))
  split=p/'outputs/protocol-20260926T181423583378Z/protocol-data.npz';np.savez(split,forda_train=np.arange(2880),forda_validation=np.arange(2880,3601),weather_probe=np.array([1.]))
  (p/'reports/data-audit.json').write_text(json.dumps({'files':[{'path':'data/forda/FordA_TRAIN.tsv','sha256':sha(raw)}]}))
  (p/'reports/evaluation-protocol-receipt.json').write_text(json.dumps({'derivative_sha256':sha(split)}))
  (course/'outputs/phase2-pilots-20261015').mkdir(parents=True);(course/'outputs/phase2-pilots-20261015/state.json').write_text(json.dumps({'active_stage':None,'heavy_process_wall_seconds_used':0}))
  return p,raw,split
 def run(p):return subprocess.run([sys.executable,'-B',str(p/'scripts/report_forda_references.py')],cwd=p,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'),capture_output=True,text=True,timeout=30)
 p,raw,split=project('changed-features');raw.write_text(raw.read_text().replace('-1\t0.0\n','-1\t999.0\n',1));r=run(p)
 assert r.returncode!=0 and 'Frozen reference input mismatch' in r.stderr,'Reporter accepted or misdiagnosed changed features: '+r.stdout+r.stderr
 assert not (p/'reports/forda-references-20261015').exists()
 p,raw,split=project('changed-split');np.savez(split,forda_train=np.arange(2880),forda_validation=np.arange(2880,3601),weather_probe=np.array([999.]))
 r=run(p);assert r.returncode!=0 and 'Frozen reference input mismatch' in r.stderr;assert not (p/'reports/forda-references-20261015').exists()
 p,raw,split=project('bad-run-binding');out=p/'outputs/forda-study-20261015/M';out.mkdir(parents=True)
 (out/'control.json').write_text(json.dumps({'status':'complete','wall_seconds':1,'peak_tree_rss_bytes':1}))
 (out/'result.json').write_text(json.dumps({'status':'complete','qa':False,'official_test_scored':False}))
 (out/'config.json').write_text(json.dumps({'bindings':{'raw_train_sha256':'0'*64,'protocol_sha256':sha(split)}}))
 r=run(p);assert r.returncode!=0 and 'Frozen reference run binding mismatch' in r.stderr;assert not (p/'reports/forda-references-20261015').exists()
 p,raw,split=project('healthy-pending');r=run(p);assert r.returncode==0,r.stdout+r.stderr
 verified=json.loads((p/'reports/forda-references-20261015/verification.json').read_text());assert verified['frozen_input_hashes_verified'] is True
 receipt={'passed':True,'synthetic_source_only':True,'changed_features_same_labels_refused':True,'changed_protocol_same_row_ids_refused':True,'conflicting_run_binding_refused_before_prediction_access':True,'healthy_pinned_inputs_accepted':True,'failed_verification_writes_no_scientific_report':True,'real_models_or_datasets_used':False,'source_sha256':sha(SCRIPT)}
path=ROOT/'reports/reference-input-identity-e2e-20261017.json';path.write_text(json.dumps(receipt,indent=2)+'\n');print(path)
