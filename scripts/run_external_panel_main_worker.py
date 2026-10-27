"""Unchanged panel fit behind a new owned-worker and isolated-cache boundary."""
import argparse,json,os,sys,time
from pathlib import Path
import run_external_panel as engine
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true');p.add_argument('--fit-config',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-at',type=float,required=True);a=p.parse_args();out=a.output.resolve()
    if a.worker:
        cfg=json.loads((out/'config.json').read_text())['fit']
        for _ in range(20):
            if (out/'launch.json').exists():break
            time.sleep(.05)
        launch=json.loads((out/'launch.json').read_text())
        import psutil
        if launch['worker_pid']!=os.getpid() or launch['supervisor_pid']!=os.getppid() or abs(psutil.Process().create_time()-launch['worker_create_time'])>.001:raise ValueError('Worker identity differs from supervisor receipt')
        target=out/'fit';target.mkdir()
    else:
        cfg=json.loads(a.fit_config.read_text())
        if cfg['qa'] is not True or cfg['dataset']!='synthetic':raise ValueError('Unsupervised fits are synthetic QA only')
        out.mkdir();target=out
    train=Path(cfg['train_path']).resolve()
    if not train.name.endswith('_TRAIN.tsv'):raise ValueError('Only canonical TRAIN input is permitted')
    allowed={train}|{Path(path).resolve() for path in cfg.get('source_sha256',{})}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(ROOT/'data') and path not in allowed:raise PermissionError('Dataset outside bound TRAIN input is closed')
    sys.addaudithook(audit);engine.setup(cfg)
    cache=target/'numba-cache';cache.mkdir();os.environ['NUMBA_CACHE_DIR']=str(cache)
    started=time.perf_counter()
    result=engine.rocket(cfg,target,a.stop_at) if cfg['model']=='MiniRocket' else engine.neural(cfg,target,a.stop_at)
    result.update(wall_seconds=time.perf_counter()-started,train_sha256=cfg['train_sha256'],config=cfg,isolated_numba_cache=str(cache))
    engine.save(target/'result.json',result)
    if a.worker:engine.save(out/'result.json',dict(status=result['status'],fit_result='fit/result.json',test_scored=False))

if __name__=='__main__':main()
