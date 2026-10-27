"""Execute the finite October18 external development panel under immutable caps."""
from pathlib import Path
import hashlib,json,os,sys,time,importlib.metadata as metadata
ROOT=Path(__file__).resolve().parents[1];COURSE=ROOT.parent;sys.path.insert(0,str(COURSE))
from cycle_stage_20261018 import run_stage,BATCH
from run_external_panel import sha,save
DATA=ROOT/'data/external-panel-20261018';OUT=ROOT/'outputs/external-panel-20261018';PY=ROOT/'.venv/bin/python';RPY=ROOT/'.venv-minirocket/bin/python'

def main():
 assert not OUT.exists();OUT.mkdir()
 import psutil
 save(OUT/'launch.json',{'controller_pid':os.getpid(),'controller_create_time':psutil.Process().create_time(),'authorized':'October18 finite pilot; no monitor or future schedule','source_sha256':sha(__file__)})
 audit=json.loads((DATA/'training-audit.json').read_text());rows=audit['datasets'];assert all(d['eligible'] for d in rows)
 sources=[Path(__file__).resolve(),ROOT/'scripts/run_external_panel.py',COURSE/'cycle_stage_20261018.py',COURSE/'research_stage.py',COURSE/'RESEARCH-PILOTS-2026-10-18.md',DATA/'training-audit.json',DATA/'source-manifest.json',ROOT/'requirements.lock.txt',ROOT/'requirements-minirocket.lock.txt']
 source_map={str(p):sha(p) for p in sources};(OUT/'code-snapshot').mkdir()
 for i,p in enumerate(sources):(OUT/'code-snapshot'/f'{i:02d}-{p.name}').write_bytes(p.read_bytes())
 save(OUT/'source-snapshot.json',source_map)
 neural_versions={k:metadata.version(k) for k in ['tensorflow','keras','numpy']}
 import subprocess
 rocket_versions=json.loads(subprocess.check_output([str(RPY),'-B','-c',"import json,importlib.metadata as m;print(json.dumps({k:m.version(k) for k in ['sktime','numba','llvmlite','numpy','scikit-learn','scipy','threadpoolctl','joblib','pandas']}))"],text=True))
 receipts=[]
 def stage(d,arm,seed,timing=False):
  config={'dataset':d['dataset'],'length':d['length'],'count':d['count'],'train_path':d['canonical_train_path'],'train_sha256':d['canonical_train_sha256'],'split_seed':d['split_seed'],'seed':seed,'model':arm,'timing':timing,'source_sha256':source_map,'versions':rocket_versions if arm=='MiniRocket' else neural_versions}
  name=f"{d['dataset']}-{arm}-"+('timing' if timing else str(seed));output=OUT/name
  recipe={'worker_script':str(ROOT/'scripts/run_external_panel.py'),'qa':timing,'source_sha256':source_map,'fit':config,'experiment':'external-development-panel-20261018'}
  control=run_stage(output,recipe,600 if arm=='MiniRocket' else 300 if timing else 600 if arm=='M' else 1200,RPY if arm=='MiniRocket' else PY,'ts');receipts.append(control);save(OUT/'receipts.json',receipts)
  if control['status']!='complete':save(OUT/'result.json',{'status':'partial','reason':'stage_not_complete','failed_stage':str(output),'receipts':receipts,'test_scored':False});raise SystemExit(1)
  return json.loads((output/'fit/result.json').read_text())
 preflight={}
 for d in rows:
  for arm in ['M','MiniRocket','FCN']:preflight[(d['dataset'],arm)]=stage(d,arm,401,True)
 state=json.loads((BATCH/'state.json').read_text());used=sum(r['wall_seconds'] for r in state['stage_receipts'] if json.loads((Path(r['output'])/'config.json').read_text())['pilot_family']=='ts');costs=[]
 for d in rows:
  for arm in ['M','MiniRocket','FCN']:
   p=preflight[(d['dataset'],arm)];projection=2*p['wall_seconds']+30 if arm=='MiniRocket' else 2*p['projected_full_fit_seconds']+90;cap=1200 if arm=='FCN' else 600
   costs.append({'dataset':d['dataset'],'model':arm,'conservative_per_fit_seconds':projection,'individual_cap_seconds':cap,'individual_pass':projection<cap})
 gate={'conservative_remaining_panel_seconds':3*sum(c['conservative_per_fit_seconds'] for c in costs)+90,'remaining_ts_seconds':5400-used,'costs':costs,'all_individual_fit_caps_pass':all(c['individual_pass'] for c in costs),'remaining_reporting_and_QA_reserve_seconds':90,'official_TEST_closed':True}
 gate['pass']=gate['all_individual_fit_caps_pass'] and gate['conservative_remaining_panel_seconds']<=gate['remaining_ts_seconds'];save(OUT/'feasibility-gate.json',gate)
 if not gate['pass']:save(OUT/'result.json',{'status':'partial','reason':'feasibility_gate_failed','gate':gate,'test_scored':False,'fits_started':0});return
 results=[]
 for seed in [401,402,403]:
  for d in rows:
   for arm in ['M','MiniRocket','FCN']:
    results.append(stage(d,arm,seed));save(OUT/'development-results.json',{'status':'running','planned':27,'completed':len(results),'test_scored':False,'results':results})
 save(OUT/'result.json',{'status':'complete','planned':27,'completed':len(results),'test_scored':False,'exploratory_development_only':True,'source_sha256':source_map,'results':results})
if __name__=='__main__':main()
