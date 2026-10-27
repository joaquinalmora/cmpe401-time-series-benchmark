"""One explicit pre-training bootstrap recovery; same original7200second ledger."""
import argparse,fcntl,json,os,signal,subprocess,sys,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from run_external_panel_main import ROOT,COURSE,sha,save,execute,order

class RetainedPrefix:
    def __init__(self,stage,prefix):self.stage=stage;self.prefix=prefix;self.reused=0
    def run_stage(self,output,recipe,seconds,python,on_stop):
        if output.name==self.prefix['name']:
            if output.resolve()!=Path(self.prefix['output']).resolve() or sha(output/'fit/result.json')!=self.prefix['result_sha256'] or sha(output/'control.json')!=self.prefix['control_sha256']:raise ValueError('Retained prefix changed')
            self.reused+=1
            if self.reused!=1:raise ValueError('Prefix reused more than once')
            return json.loads((output/'control.json').read_text())
        return self.stage.run_stage(output,recipe,seconds,python,on_stop=on_stop)


def fixture(output):
    import research_stage as stage
    if output.exists():raise ValueError('Fixture already exists')
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='recovery-queue-course-') as tmp:
        course=Path(tmp).resolve();old=course/'time-series-benchmark/outputs/original';original_fit=old/'fits/401-FordB-M';(original_fit/'fit').mkdir(parents=True)
        save(original_fit/'fit/result.json',dict(status='complete',test_scored=False,synthetic=True));save(original_fit/'control.json',dict(status='complete',wall_seconds=1.,output=str(original_fit)))
        prefix=dict(name='401-FordB-M',output=str(original_fit),result_sha256=sha(original_fit/'fit/result.json'),control_sha256=sha(original_fit/'control.json'))
        ledger=old/'ledger';ledger.mkdir();protocol=course/'protocol.md';protocol.write_text('Synthetic continuation only')
        plan=dict(research_memo='protocol.md',research_memo_sha256=sha(protocol),session_max_seconds=1800,aggregate_heavy_process_wall_seconds=7200,sampled_process_tree_memory_bytes=3000000000,cpu_threads=2)
        save(ledger/'plan.json',plan);save(ledger/'state.json',dict(status='idle',plan_sha256=sha(ledger/'plan.json'),active_stage=None,heavy_process_wall_seconds_used=1.,stage_receipts=[dict(status='complete',wall_seconds=1.,output=str(original_fit))]))
        for name in ['forda-study-training.lock','forda-pooling-training.lock']:(old.parent/name).touch()
        prepared=old.parent/'continuation';(prepared/'fits').mkdir(parents=True);(prepared/'ledger').symlink_to(ledger,target_is_directory=True);(prepared/'fits/401-FordB-M').symlink_to(original_fit,target_is_directory=True)
        worker=course/'synthetic_worker.py';worker.write_text("import argparse,json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--stop-at');a=p.parse_args();f=a.output/'fit';f.mkdir();r=dict(status='complete',test_scored=False,synthetic=True);(f/'result.json').write_text(json.dumps(r));(a.output/'result.json').write_text(json.dumps(r))\n")
        fits=[dict(name=f'{s}-{d}-{a}',config={},projected_seconds=0 if i==0 else .1,cap_seconds=40,python=sys.executable) for i,(s,d,a) in enumerate(order())]
        m=dict(seconds_cap=7200,hard_stop_at=datetime.fromtimestamp(time.time()+600,timezone.utc).isoformat(),fits=fits,worker_script=str(worker),source_sha256={str(worker):sha(worker)})
        stage.ROOT=course;stage.BATCH=ledger;runner=RetainedPrefix(stage,prefix);result=execute(prepared,m,runner,fixture=True);state=json.loads((ledger/'state.json').read_text())
        save(output/'fixture-summary.json',dict(status=result['status'],completed=result['completed'],new_workers_launched=len(list((prepared/'fits').iterdir()))-1,new_fit_order=[r['output'].split('/')[-1] for r in state['stage_receipts'][1:]],retained_prefix_unchanged=sha(original_fit/'fit/result.json')==prefix['result_sha256'],same_ledger=(prepared/'ledger').resolve()==ledger,ledger_reconciled=abs(state['heavy_process_wall_seconds_used']-sum(r['wall_seconds'] for r in state['stage_receipts']))<1e-6))


FILES=['scripts/continue_external_panel_main.py','scripts/run_external_panel_main_worker_v2.py','tests/e2e_external_main_continuation.py','tests/e2e_external_main_bootstrap.py','docs/external-panel-bootstrap-recovery-20261020.md']

def prepare(output):
    original=ROOT/'outputs/external-panel-main-20261020';m=json.loads((original/'manifest.json').read_text());r=json.loads((original/'result.json').read_text());state=json.loads((original/'ledger/state.json').read_text())
    if r['completed']!=1 or r['reason']!='stage_not_complete' or state['active_stage'] is not None:raise ValueError('Not the reviewed stopped bootstrap state')
    failed=Path(r['failed_stage'])
    if (failed/'fit').exists() or "ModuleNotFoundError: No module named 'psutil'" not in (failed/'worker.log').read_text():raise ValueError('Failure was not the reviewed pre-training bootstrap')
    for path,h in {**m['source_sha256'],**m['input_sha256']}.items():
        if sha(path)!=h:raise ValueError('Original frozen binding changed')
    qa=ROOT/'outputs/external-main-bootstrap-qa-v2-20261020';q=json.loads((qa/'e2e-receipt.json').read_text())
    if q['status']!='passed' or json.loads((qa/'control.json').read_text())['status']!='complete':raise ValueError('Actual MiniRocket bootstrap QA required')
    prefix_path=original/'fits/401-FordB-M';prefix=dict(name='401-FordB-M',output=str(prefix_path),result_sha256=sha(prefix_path/'fit/result.json'),control_sha256=sha(prefix_path/'control.json'))
    if json.loads((prefix_path/'control.json').read_text())['status']!='complete':raise ValueError('Retained scientific prefix invalid')
    sources={**m['source_sha256'],**{str(ROOT/name):sha(ROOT/name) for name in FILES}}
    inputs=dict(m['input_sha256'])
    for path in [original/'manifest.json',original/'result.json',original/'ending.json',prefix_path/'control.json',prefix_path/'config.json',*list((prefix_path/'fit').glob('*.*')),failed/'control.json',failed/'worker.log',qa/'config.json',qa/'control.json',qa/'e2e-receipt.json',qa/'fit/result.json']:
        if path.is_file():inputs[str(path)]=sha(path)
    fits=json.loads(json.dumps(m['fits']));fits[0]['projected_seconds']=0
    remaining=7200-state['heavy_process_wall_seconds_used']-20
    projected=sum(f['projected_seconds'] for f in fits)+90
    if projected>remaining or datetime.fromisoformat(m['hard_stop_at']).timestamp()-time.time()-30<projected:raise ValueError('Continuation cannot fit unchanged remaining budget/window')
    return dict(m,scope='external-development-panel-bootstrap-continuation',project_root=str(ROOT),source_sha256=sources,input_sha256=inputs,fits=fits,worker_script=str(ROOT/'scripts/run_external_panel_main_worker_v2.py'),retained_prefix=prefix,original_main=str(original),ledger=str(original/'ledger'),ledger_plan_sha256=sha(original/'ledger/plan.json'),ledger_state_sha256_at_freeze=sha(original/'ledger/state.json'),charged_seconds_at_freeze=state['heavy_process_wall_seconds_used'],continuation_setup_debit_seconds=20,remaining_fits=26,new_cap_created=False,only_one_pretraining_bootstrap_recovery=True)


def validate(prepared,activation):
    m=json.loads((prepared/'manifest.json').read_text());a=json.loads(activation.read_text());now=datetime.now(timezone.utc)
    if m['scope']!='external-development-panel-bootstrap-continuation' or a['scope']!=m['scope'] or a['authorized'] is not True:raise ValueError('Wrong continuation authority')
    if m['project_root']!=str(ROOT) or not prepared.is_relative_to(ROOT/'outputs') or a['manifest_sha256']!=sha(prepared/'manifest.json'):raise ValueError('Wrong continuation preparation')
    issued=datetime.fromisoformat(a['authorized_at']);expiry=datetime.fromisoformat(a['expires_at']);deadline=datetime.fromisoformat(m['hard_stop_at'])
    if not 0<=(now-issued).total_seconds()<=3600 or not now<expiry<=deadline or a['hard_stop_at']!=m['hard_stop_at']:raise ValueError('Expired continuation')
    if a['seconds_cap']!=7200 or a['cpu_threads']!=2 or a['sampled_memory_bytes']!=3000000000 or a['ledger']!=m['ledger'] or not a['user_instruction'].strip():raise ValueError('Continuation resource binding differs')
    if (prepared/'activation-consumed.json').exists():raise ValueError('Continuation already consumed')
    for path,h in {**m['source_sha256'],**m['input_sha256']}.items():
        if sha(path)!=h:raise ValueError('Continuation binding changed: '+path)
    if sha(Path(m['ledger'])/'state.json')!=m['ledger_state_sha256_at_freeze'] or sha(Path(m['ledger'])/'plan.json')!=m['ledger_plan_sha256']:raise ValueError('Original ledger changed since continuation freeze')
    return m,a


def run(prepared,activation):
    import psutil
    import research_stage as stage
    m,a=validate(prepared,activation);stopped=False;guard=None
    def stop(*unused):
        nonlocal stopped
        stopped=True
    for s in [signal.SIGTERM,signal.SIGINT]:signal.signal(s,stop)
    with (COURSE/'outputs/phase2-pilots-20261015/compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (prepared/'activation-consumed.json').open('x') as f:json.dump(dict(a,consumed_at=datetime.now(timezone.utc).isoformat()),f,indent=2)
        ledger=Path(m['ledger']);state=json.loads((ledger/'state.json').read_text());state['stage_receipts'].append(dict(kind='bootstrap_continuation_setup_debit',status='complete',wall_seconds=20.));state['heavy_process_wall_seconds_used']+=20.;save(ledger/'state.json',state)
        save(prepared/'launch.json',dict(controller_pid=os.getpid(),controller_create_time=psutil.Process().create_time(),manifest_sha256=sha(prepared/'manifest.json'),original_ledger=str(ledger),started_at=datetime.now(timezone.utc).isoformat()))
        os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')
        stage.BATCH=ledger
        try:
            guard=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            save(prepared/'sleep-guard.json',dict(pid=guard.pid,create_time=psutil.Process(guard.pid).create_time(),bound_to_controller=os.getpid()))
            result=execute(prepared,m,RetainedPrefix(stage,m['retained_prefix']),lambda:stopped,on_stop=stop)
            from report_external_panel_main import report
            begin=time.monotonic();report(prepared,ROOT/'reports/external-panel-main-recovered-20261020')
            state=json.loads((ledger/'state.json').read_text());debit=time.monotonic()-begin;state['stage_receipts'].append(dict(kind='continuation_cached_reporting',status='complete',wall_seconds=debit));state['heavy_process_wall_seconds_used']+=debit;save(ledger/'state.json',state)
            save(prepared/'ending.json',dict(status=result['status'],completed=result['completed'],reason=result['reason'],finished_at=datetime.now(timezone.utc).isoformat(),original_ledger=str(ledger),no_automatic_continuation=True,test_scored=False))
        finally:
            if guard is not None and guard.poll() is None:guard.terminate();guard.wait(timeout=3)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fixture');f.add_argument('--output',type=Path,required=True)
    f=sub.add_parser('prepare');f.add_argument('--output',type=Path,required=True)
    for name in ['run','check-activation']:
        f=sub.add_parser(name);f.add_argument('--prepared',type=Path,required=True);f.add_argument('--activation',type=Path,required=True)
    a=p.parse_args()
    if a.command=='fixture':fixture(a.output.resolve())
    elif a.command=='prepare':
        if a.output.exists():raise ValueError('Continuation preparation exists')
        m=prepare(a.output);a.output.mkdir(parents=True);save(a.output/'manifest.json',m);(a.output/'ledger').symlink_to(m['ledger'],target_is_directory=True);(a.output/'fits').mkdir();(a.output/'fits/401-FordB-M').symlink_to(m['retained_prefix']['output'],target_is_directory=True)
    elif a.command=='check-activation':validate(a.prepared.resolve(),a.activation.resolve());print('Continuation verified; no worker started')
    else:run(a.prepared.resolve(),a.activation.resolve())

if __name__=='__main__':main()
