"""New bounded external-development batch; historical pilot is immutable."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1];COURSE=ROOT.parent
sys.path.insert(0,str(COURSE))

FILES=('scripts/report_external_panel_main.py','tests/e2e_external_main_report.py','scripts/run_external_panel_main.py','scripts/run_external_panel_main_worker.py','tests/e2e_external_main.py','tests/e2e_external_main_prepare.py','tests/e2e_external_main_worker.py','docs/external-panel-main-20261020.md','scripts/run_weather.py','scripts/run_forda_study_queue.py')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def order():return [(s,d,a) for s in [401,402,403] for d in ['FordB','Wafer','ECG200'] for a in ['M','MiniRocket','FCN']]


def execute(prepared,manifest,stage,stopping=lambda:False,fixture=False,on_stop=lambda:None):
    ledger=prepared/'ledger';receipts=[];results=[];reason=None;failed=None
    deadline=datetime.fromisoformat(manifest['hard_stop_at']).timestamp()
    reserve=0 if fixture else 90
    for index,fit in enumerate(manifest['fits']):
        state=json.loads((ledger/'state.json').read_text());remaining=manifest['seconds_cap']-state['heavy_process_wall_seconds_used']
        projection=sum(row['projected_seconds'] for row in manifest['fits'][index:])+reserve
        if stopping():reason='user_stop';break
        if remaining<projection or deadline-time.time()-30<projection:reason='remaining_feasibility_or_window';break
        output=prepared/'fits'/fit['name'];output.parent.mkdir(exist_ok=True)
        config=dict(fit['config'],source_sha256=manifest['source_sha256'])
        recipe=dict(worker_script=manifest['worker_script'],qa=fixture,source_sha256=manifest['source_sha256'],fit=config,experiment='external-development-panel-main-20261020')
        control=stage.run_stage(output,recipe,min(fit['cap_seconds'],remaining-reserve,deadline-time.time()-30),fit['python'],on_stop=on_stop)
        receipts.append(control);save(prepared/'receipts.json',receipts)
        if control['status']!='complete':reason='stage_not_complete';failed=str(output);break
        result=json.loads((output/'fit/result.json').read_text())
        if result['status']!='complete' or result['test_scored']:raise ValueError('Invalid completed scientific receipt')
        results.append(result);save(prepared/'development-results.json',dict(status='running',planned=27,completed=len(results),test_scored=False,results=results))
    result=dict(status='complete' if len(results)==27 else 'partial',planned=27,completed=len(results),reason=reason,failed_stage=failed,receipts=receipts,results=results,test_scored=False,exploratory_development_only=True,no_automatic_retry=True,source_sha256=manifest['source_sha256'])
    save(prepared/'result.json',result);return result


def fixture(args):
    import research_stage as stage
    import psutil
    destination=args.output.resolve()
    if destination.exists():raise ValueError('Refusing to overwrite fixture evidence')
    destination.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='external-queue-course-') as tmp:
        course=Path(tmp).resolve();prepared=course/'time-series-benchmark/outputs/fixture';ledger=prepared/'ledger';ledger.mkdir(parents=True)
        for name in ['forda-study-training.lock','forda-pooling-training.lock']:(prepared.parents[0]/name).touch()
        worker=course/'synthetic_worker.py'
        worker.write_text("import argparse,json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--stop-at');a=p.parse_args();c=json.loads((a.output/'config.json').read_text());status='partial' if c['fit']['fail'] else 'complete';f=a.output/'fit';f.mkdir();r=dict(status=status,test_scored=False,synthetic=True);(f/'result.json').write_text(json.dumps(r));(a.output/'result.json').write_text(json.dumps(r))\n")
        protocol=course/'protocol.md';protocol.write_text('Synthetic queue supervision only; no model or data.')
        plan=dict(research_memo='protocol.md',research_memo_sha256=sha(protocol),session_max_seconds=1800,aggregate_heavy_process_wall_seconds=7200,sampled_process_tree_memory_bytes=3000000000,cpu_threads=2)
        save(ledger/'plan.json',plan);save(ledger/'state.json',dict(status='idle',plan_sha256=sha(ledger/'plan.json'),active_stage=None,heavy_process_wall_seconds_used=0,stage_receipts=[]))
        fits=[dict(name=f'{seed}-{data}-{arm}',config=dict(fail=i==args.fail_index),projected_seconds=.1,cap_seconds=40,python=sys.executable) for i,(seed,data,arm) in enumerate(order())]
        manifest=dict(seconds_cap=7200,hard_stop_at=datetime.fromtimestamp(time.time()+600,timezone.utc).isoformat(),source_sha256={str(worker):sha(worker)},worker_script=str(worker),fits=fits)
        stage.ROOT=course;stage.BATCH=ledger
        stopped=False;calls=0
        def request_stop():
            nonlocal stopped
            stopped=True
        class CompletionBoundary:
            def run_stage(self,*a,**kw):
                nonlocal calls
                result=stage.run_stage(*a,**kw);calls+=1
                if calls==args.stop_after:kw['on_stop']()
                return result
        runner=CompletionBoundary() if args.stop_after>0 else stage
        result=execute(prepared,manifest,runner,stopping=lambda:stopped,fixture=True,on_stop=request_stop)
        state=json.loads((ledger/'state.json').read_text());identities=[]
        for folder in sorted((prepared/'fits').iterdir()):
            launch=json.loads((folder/'launch.json').read_text())
            try:p=psutil.Process(launch['worker_pid']);alive=abs(p.create_time()-launch['worker_create_time'])<.001 and p.is_running() and p.status()!=psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:alive=False
            identities.append(not alive)
        summary=dict(status=result['status'],reason=result['reason'],completed=result['completed'],mode='synthetic_queue_only',real_arrays_read=False,fit_order=[row['name'] for row in fits[:len(result['receipts'])]],ledger_reconciled=abs(state['heavy_process_wall_seconds_used']-sum(r['wall_seconds'] for r in state['stage_receipts']))<1e-6,owned_workers_ended=all(identities),max_concurrent_workers=1,stages_launched=len(result['receipts']),no_automatic_retry=True)
        save(destination/'fixture-summary.json',summary)



def prepare(root,prior,qa,deadline):
    root,prior,qa=Path(root).resolve(),Path(prior).resolve(),Path(qa).resolve()
    sources=json.loads((prior/'source-snapshot.json').read_text());inputs={};bridges=[]
    def verify_source(path,expected):
        actual=sha(path)
        if actual==expected:return
        archived=prior/'code-snapshot/07-requirements.lock.txt'
        if Path(path).resolve()!=(root/'requirements.lock.txt').resolve() or sha(archived)!=expected:raise ValueError('Prior source/data binding changed: '+path)
        old=archived.read_text();current=Path(path).read_text()
        if old.count('certifi==2026.7.22\n')!=1 or current!=old.replace('certifi==2026.7.22\n','certifi==2026.10.19\n'):raise ValueError('Lock change exceeds offline certificate-only bridge')
        sources[path]=actual;sources[str(archived)]=expected
        if not bridges:bridges.append(dict(path=path,archived_lock=str(archived),archived_sha256=expected,current_sha256=actual,only_changed_package='certifi',prior_version='2026.7.22',current_version='2026.10.19',reason='Certificate bundle only; fitting is offline and all other pinned bytes plus actual training runtime must match'))
    def bind(path):
        inputs[str(path)]=sha(path)
        return json.loads(path.read_text())
    bind(prior/'source-snapshot.json');gate=bind(prior/'feasibility-gate.json');ending=bind(prior/'result.json')
    if ending['reason']!='feasibility_gate_failed' or (prior/'development-results.json').exists():raise ValueError('Previous panel was not an unstarted resource stop')
    qcfg=bind(qa/'config.json');qc=bind(qa/'control.json');qr=bind(qa/'result.json')
    if qc['status']!='complete' or qr['status']!='complete' or qc['config_sha256']!=sha(qa/'config.json'):raise ValueError('Prior QA did not pass')
    sources.update(qcfg['source_sha256'])
    for path,h in list(sources.items()):verify_source(path,h)
    for path in list(sources):
        if Path(path).name=='training-audit.json':
            for data in json.loads(Path(path).read_text())['datasets']:
                for field in ['archive','train_path','canonical_train_path']:
                    expected=data['archive_sha256' if field=='archive' else 'train_sha256' if field=='train_path' else 'canonical_train_sha256']
                    if sha(data[field])!=expected:raise ValueError('Prior raw TRAIN/archive identity changed')
                    inputs[data[field]]=expected
    configurations={};runtime_cache={};costs={(c['dataset'],c['model']):c['conservative_per_fit_seconds'] for c in gate['costs']}
    for data in ['FordB','Wafer','ECG200']:
        for arm in ['M','MiniRocket','FCN']:
            folder=prior/f'{data}-{arm}-timing';config=bind(folder/'config.json');control=bind(folder/'control.json');result=bind(folder/'fit/result.json')
            if control['status']!='complete' or control['config_sha256']!=sha(folder/'config.json') or result['status']!='complete' or not result['timing_only'] or result['test_scored'] or result['development_accuracy_computed']:raise ValueError('Invalid timing receipt')
            fit=config['fit']
            if fit['dataset']!=data or fit['model']!=arm or not fit['timing'] or not Path(fit['train_path']).name.endswith('_TRAIN.tsv') or sha(fit['train_path'])!=fit['train_sha256']:raise ValueError('Timing input identity changed')
            for path,h in config['source_sha256'].items():
                verify_source(path,h)
            python=root/('.venv-minirocket/bin/python' if arm=='MiniRocket' else '.venv/bin/python')
            if fit['versions']:
                if str(python) not in runtime_cache:
                    lock=root/('requirements-minirocket.lock.txt' if arm=='MiniRocket' else 'requirements.lock.txt')
                    expected=dict(re.findall(r'^([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s\\]+)',lock.read_text(),re.MULTILINE))
                    code="import json,importlib.metadata as m;print(json.dumps({k:m.version(k) for k in "+repr(list(expected))+"}))"
                    actual=json.loads(subprocess.check_output([str(python),'-B','-c',code],text=True))
                    if actual!=expected:raise ValueError('Installed runtime differs from full current lock')
                    runtime_cache[str(python)]=actual
                actual=runtime_cache[str(python)]
                if any(actual[package]!=version for package,version in fit['versions'].items()):raise ValueError('Pinned training runtime differs from prior timing')
                fit=dict(fit,versions=actual)
            configurations[(data,arm)]=(fit,str(python));inputs[fit['train_path']]=fit['train_sha256']
    if not gate['all_individual_fit_caps_pass'] or gate['conservative_remaining_panel_seconds']>7020:raise ValueError('New fixed budget cannot fit unchanged panel')
    if datetime.fromisoformat(deadline)<=datetime.now(timezone.utc):raise ValueError('Deadline is past')
    sources.update({str((root/name).resolve()):sha(root/name) for name in FILES})
    fits=[]
    for seed,data,arm in order():
        config,python=configurations[(data,arm)];config=dict(config,seed=seed,timing=False)
        fits.append(dict(name=f'{seed}-{data}-{arm}',config=config,python=python,projected_seconds=costs[(data,arm)],cap_seconds=1200 if arm=='FCN' else 600))
    return dict(status='prepared_not_activated',scope='external-development-panel-main',project_root=str(root),source_sha256=sources,input_sha256=inputs,fits=fits,worker_script=str(root/'scripts/run_external_panel_main_worker.py'),seconds_cap=7200,cpu_threads=2,sampled_memory_bytes=3000000000,hard_stop_at=deadline,prior_pilot=str(prior),provenance_bridges=bridges,official_TEST_closed=True,prior_projection_seconds=gate['conservative_remaining_panel_seconds'],setup_QA_debit_seconds=90,reporting_reserve_seconds=90)


def validate(prepared,activation):
    if activation is None:raise ValueError('Fresh main-batch activation required')
    prepared=Path(prepared).resolve();m=json.loads((prepared/'manifest.json').read_text());a=json.loads(Path(activation).read_text())
    if not prepared.is_relative_to(ROOT/'outputs') or m['project_root']!=str(ROOT):raise ValueError('Wrong project preparation')
    now=datetime.now(timezone.utc);issued=datetime.fromisoformat(a['authorized_at']);expiry=datetime.fromisoformat(a['expires_at']);deadline=datetime.fromisoformat(m['hard_stop_at'])
    if a['authorized'] is not True or a['scope']!='external-development-panel-main':raise ValueError('Wrong main activation scope')
    if not 0<=(now-issued).total_seconds()<=3600 or not now<expiry<=deadline or a['hard_stop_at']!=m['hard_stop_at']:raise ValueError('Expired or changed main window')
    if a['seconds_cap']!=7200 or a['cpu_threads']!=2 or a['sampled_memory_bytes']!=3000000000 or a['ledger']!=str(prepared/'ledger'):raise ValueError('Main resource binding differs')
    if a['manifest_sha256']!=sha(prepared/'manifest.json') or not a['user_instruction'].strip():raise ValueError('Wrong manifest or absent instruction')
    if (prepared/'activation-consumed.json').exists():raise ValueError('Main activation already consumed; no retry')
    for path,h in {**m['source_sha256'],**m['input_sha256']}.items():
        if sha(path)!=h:raise ValueError('Frozen main binding changed: '+path)
    return m,a


def run_main(prepared,activation):
    import psutil
    import research_stage as stage
    m,a=validate(prepared,activation);prepared=Path(prepared).resolve();guard=None;stopped=False
    def on_stop(*unused):
        nonlocal stopped
        stopped=True
    for signum in [signal.SIGTERM,signal.SIGINT]:signal.signal(signum,on_stop)
    with (COURSE/'outputs/phase2-pilots-20261015/compute.lock').open('a') as global_lock:
        fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (prepared/'activation-consumed.json').open('x') as f:json.dump(dict(a,consumed_at=datetime.now(timezone.utc).isoformat()),f,indent=2)
        ledger=prepared/'ledger';ledger.mkdir()
        protocol=ROOT/'docs/external-panel-main-20261020.md'
        plan=dict(research_memo=str(protocol.relative_to(COURSE)),research_memo_sha256=sha(protocol),session_max_seconds=1800,aggregate_heavy_process_wall_seconds=7200,sampled_process_tree_memory_bytes=3000000000,cpu_threads=2,hard_stop_at=m['hard_stop_at'])
        save(ledger/'plan.json',plan);save(ledger/'state.json',dict(status='idle',plan_sha256=sha(ledger/'plan.json'),active_stage=None,heavy_process_wall_seconds_used=90.,stage_receipts=[dict(kind='conservative_setup_QA_debit',status='complete',wall_seconds=90.)]))
        stage.BATCH=ledger
        identity=dict(controller_pid=os.getpid(),controller_create_time=psutil.Process().create_time(),manifest_sha256=sha(prepared/'manifest.json'),started_at=datetime.now(timezone.utc).isoformat())
        save(prepared/'launch.json',identity)
        os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')
        try:
            guard=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            save(prepared/'sleep-guard.json',dict(pid=guard.pid,create_time=psutil.Process(guard.pid).create_time(),bound_to_controller=os.getpid()))
            result=execute(prepared,m,stage,lambda:stopped,on_stop=on_stop)
            from report_external_panel_main import report
            reporting_started=time.monotonic();report(prepared,ROOT/'reports/external-panel-main-20261020')
            state=json.loads((ledger/'state.json').read_text());debit=time.monotonic()-reporting_started
            state['stage_receipts'].append(dict(kind='cached_reporting',status='complete',wall_seconds=debit));state['heavy_process_wall_seconds_used']+=debit;save(ledger/'state.json',state)
            save(prepared/'ending.json',dict(status=result['status'],completed=result['completed'],reason=result['reason'],finished_at=datetime.now(timezone.utc).isoformat(),test_scored=False,no_automatic_continuation=True))
        finally:
            if guard is not None and guard.poll() is None:guard.terminate();guard.wait(timeout=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fixture');f.add_argument('--output',type=Path,required=True);f.add_argument('--fail-index',type=int,default=-1);f.add_argument('--stop-after',type=int,default=-1)
    r=sub.add_parser('run');r.add_argument('--prepared',type=Path,required=True);r.add_argument('--activation',type=Path)
    c=sub.add_parser('check-activation');c.add_argument('--prepared',type=Path,required=True);c.add_argument('--activation',type=Path,required=True)
    p=sub.add_parser('prepare');p.add_argument('--prior',type=Path,default=ROOT/'outputs/external-panel-20261018');p.add_argument('--qa',type=Path,default=ROOT/'outputs/external-panel-qa4-20261018');p.add_argument('--output',type=Path,required=True);p.add_argument('--hard-stop',required=True)
    args=parser.parse_args()
    if args.command=='fixture':fixture(args)
    elif args.command=='prepare':
        if args.output.exists():raise ValueError('Main preparation already exists')
        m=prepare(ROOT,args.prior,args.qa,args.hard_stop);args.output.mkdir(parents=True);save(args.output/'manifest.json',m)
    elif args.command=='check-activation':validate(args.prepared,args.activation);print('Main activation verified; no worker started')
    else:run_main(args.prepared,args.activation)

if __name__=='__main__':main()
