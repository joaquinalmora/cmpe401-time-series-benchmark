"""Small actual model through new cache-isolating wrapper; no official data."""
import hashlib,json,os
from pathlib import Path
import subprocess,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[1]

def run():
    import numpy as np
    with tempfile.TemporaryDirectory(prefix='external-main-worker-') as tmp:
        tmp=Path(tmp);raw=np.column_stack([np.array([-1,1]*20),np.random.default_rng(471).normal(size=(40,96))]);path=tmp/'synthetic_TRAIN.tsv';np.savetxt(path,raw,delimiter='\t')
        cfg=dict(qa=True,dataset='synthetic',model='M',seed=401,split_seed=431,length=96,count=40,train_path=str(path),train_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),epochs=2)
        config=tmp/'config.json';config.write_text(json.dumps(cfg));output=tmp/'fit'
        cmd=[sys.executable,'-B',str(ROOT/'scripts/run_external_panel_main_worker.py'),'--fit-config',str(config),'--output',str(output),'--stop-at',str(time.time()+90)]
        done=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'));assert done.returncode==0,done.stderr
        r=json.loads((output/'result.json').read_text());assert r['status']=='complete' and r['reload_verified_against_selected_epoch'] and r['test_scored'] is False
        assert len(r['history'])==2 and set(r['train_ids']).isdisjoint(r['development_ids'])
        assert Path(r['isolated_numba_cache']).is_relative_to(output.resolve())
        assert subprocess.run(cmd,capture_output=True).returncode!=0
        forbidden=tmp/'synthetic_TEST.tsv';forbidden.write_bytes(b'never read');cfg.update(train_path=str(forbidden),train_sha256=hashlib.sha256(forbidden.read_bytes()).hexdigest());config.write_text(json.dumps(cfg))
        bad=cmd.copy();bad[bad.index(str(output))]=str(tmp/'refused');refused=subprocess.run(bad,capture_output=True,text=True);assert refused.returncode!=0 and 'TRAIN' in refused.stderr
        return dict(status='passed',mode='tiny_synthetic_model_only',checks=['frozen fitting engine through new wrapper','twoepoch actual M fit and selected prediction reload','new isolated cache path','overwrite and TEST path refused'],command='.venv/bin/python -B tests/e2e_external_main_worker.py')

if __name__=='__main__':
    result=run()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
