"""Real-process TRAIN-only reference checks; synthetic data only."""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'scripts/run_external_panel.py'
PYTHONS={'M':ROOT/'.venv/bin/python','FCN':ROOT/'.venv/bin/python','MiniRocket':ROOT/'.venv-minirocket/bin/python'}
def execute(cfg,out):
 c=out.parent/(out.name+'-config.json');c.write_text(json.dumps(cfg));r=subprocess.run([str(PYTHONS[cfg['model']]),'-B',str(SCRIPT),'--fit-config',str(c),'--output',str(out),'--stop-at',str(time.time()+100)],capture_output=True,text=True,timeout=110);return r
results=[]
with tempfile.TemporaryDirectory(prefix='panel integration fixture ') as td:
 base=Path(td)
 for length,arm in [(96,'M'),(152,'FCN'),(500,'MiniRocket')]:
  rng=np.random.default_rng(1400+length);labels=np.array([-7 if i%2==0 else 4 for i in range(48)]);grid=np.arange(length)/length
  values=np.array([np.sin(2*np.pi*(3 if y==-7 else 9)*grid+rng.uniform(0,6.28))+.02*rng.normal(size=length) for y in labels]);raw=np.column_stack([labels,values]);data=base/f'{arm}_TRAIN.tsv';np.savetxt(data,raw,delimiter='\t')
  cfg={'dataset':'synthetic','length':length,'count':48,'train_path':str(data),'train_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'split_seed':431,'seed':401,'model':arm,'qa':True,'epochs':2}
  out=base/(arm+'-first');r=execute(cfg,out);assert r.returncode==0,r.stderr[-3000:];a=json.loads((out/'result.json').read_text());assert a['status']=='complete' and a['test_scored'] is False and a['input_shape']==[length,1];assert a['train_count']==38 and a['development_count']==10 and a['classes']==[-7.,4.] and a['reload_verified'];assert not set(a['train_ids'])&set(a['development_ids'])
  repeat=base/(arm+'-repeat');r=execute(cfg,repeat);assert r.returncode==0,r.stderr[-3000:];b=json.loads((repeat/'result.json').read_text());assert a['development_predictions']==b['development_predictions']
  if arm in ('M','FCN'):
   aa=np.load(out/'development-predictions.npz')['probability'];bb=np.load(repeat/'development-predictions.npz')['probability'];np.testing.assert_allclose(aa,bb,rtol=1e-7,atol=1e-7);assert len(a['history'])==2
   np.testing.assert_allclose(np.load(out/'selected-epoch-probabilities.npz')['probability'],aa,rtol=1e-7,atol=1e-7);assert a['reload_verified_against_selected_epoch'] and a['selected_cross_entropy_matches_history']
  else:
   changed=raw.copy();changed[a['development_ids'],1:]*=-3;changed[a['development_ids'],1:]+=7;different=base/'changed_TRAIN.tsv';np.savetxt(different,changed,delimiter='\t');c={**cfg,'train_path':str(different),'train_sha256':hashlib.sha256(different.read_bytes()).hexdigest()};dest=base/'rocket-mutated-development';r=execute(c,dest);assert r.returncode==0,r.stderr[-3000:]
   before=np.load(out/'fitted-state.npz');after=np.load(dest/'fitted-state.npz');assert before.files==after.files
   for k in before.files:np.testing.assert_allclose(before[k],after[k],rtol=1e-10,atol=1e-10)
  assert execute(cfg,out).returncode!=0
  forbidden=base/f'{arm}_TEST.tsv';forbidden.write_text('TEST sentinel must never be read');r=execute({**cfg,'train_path':str(forbidden)},base/(arm+'-test-refusal'));assert r.returncode!=0 and ('TEST' in r.stderr)
  results.append({'model':arm,'length':length,'repeatability_verified':True,'reload_verified':True,'TEST_refused':True,'overwrite_refused':True,'development_mutation_does_not_change_fit':arm=='MiniRocket'})
print(json.dumps({'status':'complete','synthetic_only':True,'checks':results},indent=2))
