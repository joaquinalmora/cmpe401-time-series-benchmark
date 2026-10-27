"""Actual MiniRocket-environment owned bootstrap; charges the original ledger."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT.parent),str(ROOT/'scripts')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker-script',type=Path,required=True);a=p.parse_args()
    import numpy as np
    import research_stage as stage
    from run_external_panel_main import sha,save
    original=ROOT/'outputs/external-panel-main-20261020';m=json.loads((original/'manifest.json').read_text())
    output=a.output.resolve();inputs=output.parent/(output.name+'-inputs');inputs.mkdir()
    grid=np.arange(96)/96;rng=np.random.default_rng(479);y=np.array([-7,4]*24)
    x=np.array([np.sin(2*np.pi*(3 if label==-7 else 9)*grid+rng.uniform(0,6.28))+.02*rng.normal(size=96) for label in y]);data=inputs/'synthetic_TRAIN.tsv';np.savetxt(data,np.column_stack([y,x]),delimiter='\t')
    cfg=dict(qa=True,dataset='synthetic',model='MiniRocket',seed=401,split_seed=431,length=96,count=48,train_path=str(data),train_sha256=sha(data),timing=False,versions=m['fits'][1]['config']['versions'])
    sources={**m['source_sha256'],str(a.worker_script.resolve()):sha(a.worker_script),str(Path(__file__).resolve()):sha(__file__)}
    recipe=dict(worker_script=str(a.worker_script.resolve()),qa=True,source_sha256=sources,fit=dict(cfg,source_sha256=sources),experiment='external-panel-psutil-free-bootstrap-QA')
    stage.BATCH=original/'ledger'
    with (ROOT.parent/'outputs/phase2-pilots-20261015/compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        control=stage.run_stage(output,recipe,180,ROOT/'.venv-minirocket/bin/python')
    assert control['status']=='complete',(output/'worker.log').read_text()[-2500:]
    r=json.loads((output/'fit/result.json').read_text());assert r['dataset']=='synthetic' and r['model']=='MiniRocket' and r['reload_verified'] and not r['test_scored']
    assert r['classes']==[-7.,4.] and r['features']==9996 and set(r['train_ids']).isdisjoint(r['development_ids'])
    assert Path(r['isolated_numba_cache']).is_relative_to(output)
    save(output/'e2e-receipt.json',dict(status='passed',mode='actual_pinned_MiniRocket_environment_synthetic_only',checks=['worker PID/PPID bootstrap without psutil in MiniRocket environment','supervisor owned-create-time/resource control','actual MiniRocket fit/serialization/reload','isolated cache and TRAIN-only data','QA charged to original7200secondledger'],wall_seconds=control['wall_seconds'],peak_tree_rss_bytes=control['peak_tree_rss_bytes']))
    print(json.dumps(dict(status='passed',wall_seconds=control['wall_seconds'],peak_tree_rss_bytes=control['peak_tree_rss_bytes'])))

if __name__=='__main__':main()
