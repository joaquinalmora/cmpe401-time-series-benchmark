"""One fresh AP1e-3 fit, with committed session continuation and immutable caps."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from run_forda_minirocket import ROOT,COURSE,RAW_SHA,PROTOCOL_SHA,sha,save
import run_forda_reference as core
STOP=False
OWN_PRODUCTION=False


def stop(*args):
    global STOP
    STOP=True


def continuation(trial,previous,qa=False):
    c=json.loads((previous/'control.json').read_text());r=json.loads((previous/'result.json').read_text())
    assert c['status']=='complete' and c['returncode']==0 and c['termination_reason'] is None,'Prior session did not end normally'
    assert c['config_sha256']==sha(previous/'config.json'),'Prior config changed'
    cfg=json.loads((previous/'config.json').read_text());assert cfg['trial_output']==str(trial) and cfg['qa']==qa
    assert cfg['trial_config_sha256']==sha(trial/'config.json')
    assert r['training_status']=='paused' and r['continuation_allowed'],'Prior pause cannot be resumed'
    allowed=['session_window','signal_or_window_before_validation']+(['synthetic_requested_mid_epoch_pause'] if qa else [])
    assert r['reason'] in allowed,'Unexpected pause reason'
    state=json.loads((trial/'fit/state.json').read_text());assert state['status']=='paused'
    for kind in ['checkpoint','variables']:
        assert sha(trial/'fit'/state[kind+'_file'])==state[kind+'_sha256'],'Corrupt paused checkpoint'
    assert state['optimizer_steps']==r['optimizer_steps'] and sha(trial/'fit/state.json')==r['state_sha256']
    return state


def worker(out,stop_at):
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    cfg=json.loads((out/'config.json').read_text());trial=Path(cfg['trial_output'])
    assert cfg['trial_config_sha256']==sha(trial/'config.json')
    for name,digest in cfg['source_sha256'].items():
        source=Path(name);assert sha(source)==digest
        dest=out/'code-snapshot'/source.relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    save(out/'source-snapshot.json',cfg['source_sha256'])
    if cfg['previous_session']:continuation(trial,Path(cfg['previous_session']),cfg['qa'])
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--part','--output',str(trial),'--stop-at',str(stop_at),'--pause-steps',str(cfg['pause_steps'])]
    if cfg['previous_session']:command.append('--resume')
    with (out/'training.log').open('w') as log:
        p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        while p.poll() is None:
            if STOP:p.terminate()
            time.sleep(.1)
        assert p.wait()==0,'AP worker failed; preserve logs/checkpoints and do not restart'
    result=json.loads((trial/'fit/result.json').read_text());state=json.loads((trial/'fit/state.json').read_text())
    allowed=result['status']=='paused' and not STOP and (result['reason']=='session_window' or result['reason']=='signal_or_window_before_validation' and time.time()>=stop_at or cfg['qa'] and result['reason']=='synthetic_requested_mid_epoch_pause')
    session_complete=result['status']=='complete' or allowed
    save(out/'result.json',{'status':'complete' if session_complete else 'paused','training_status':result['status'],'reason':result.get('reason'),'continuation_allowed':allowed,'optimizer_steps':state['optimizer_steps'],'state_sha256':sha(trial/'fit/state.json'),'qa':cfg['qa'],'official_test_scored':False})


def trial_config(trial,qa):
    versions={k:metadata.version(k) for k in ['tensorflow','keras','numpy']}
    old=ROOT/'outputs/forda-study-20261015/AP/config.json';historical=json.loads(old.read_text())
    assert historical['bindings']['versions']==versions and historical['bindings']['model_builder_sha256']==sha(ROOT/'scripts/forda_study_models.py')
    assert historical['bindings']['raw_train_sha256']==RAW_SHA and historical['bindings']['protocol_sha256']==PROTOCOL_SHA
    assert (historical['seed'],historical['batch_size'],historical['epochs'],historical['patience'])==(401,8,50,10)
    files=[Path(__file__).resolve(),ROOT/'scripts/run_forda_reference.py',ROOT/'scripts/run_forda_minirocket.py',ROOT/'scripts/forda_study_models.py',ROOT/'scripts/run_weather.py',ROOT/'scripts/run_forda_study_queue.py',COURSE/'research_stage.py',ROOT/'docs/forda-ap-lr-followup.md',ROOT/'scripts/report_forda_ap_followup.py',old,old.parent/'result.json',ROOT/'reports/forda-study-20261015-verification.json']
    cfg={'qa':qa,'arm':'AP','seed':401,'recipe':{'batch':8,'epochs':50,'patience':10,'lr_patience':0,'initial_lr':.001,'minimum_lr':.001},'versions':versions,'source_sha256':{str(p):sha(p) for p in files},'aggregate_fit_seconds':3600,'session_seconds':1800,'max_sessions':2,'raw_train_sha256':RAW_SHA,'split_sha256':PROTOCOL_SHA,'official_test_scored':False,'historical_initial_tensor_cache_available':False,'initialization':'unchanged historical constructor hash and explicit seed401; no historical raw initial tensor cache retained'}
    original=json.loads((ROOT/'reports/forda-study-20261015-verification.json').read_text())['evidence_sha256'];assert sha(old.parent/'result.json')==original[str(old.parent/'result.json')]
    trial.mkdir(parents=True);save(trial/'config.json',cfg);return cfg


def session(trial,previous,index,qa=False,pause_steps=0,window=1800):
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    cfg=json.loads((trial/'config.json').read_text());assert cfg['aggregate_fit_seconds']==3600 and cfg['session_seconds']==1800 and cfg['max_sessions']==2
    out=trial/'sessions'/f'session-{index:02d}';out.parent.mkdir(exist_ok=True)
    if previous:continuation(trial,previous,qa)
    recipe={**cfg,'worker_script':str(Path(__file__).resolve()),'trial_output':str(trial),'trial_config_sha256':sha(trial/'config.json'),'previous_session':str(previous) if previous else None,'pause_steps':pause_steps,'experiment_family':'forda-ap-lr-20261015'}
    receipt=run_stage(out,recipe,min(window,1800),ROOT/'.venv/bin/python',on_stop=stop);return out,receipt


def qa_run(out):
    import numpy as np
    out.mkdir(parents=True);start=time.monotonic();stages=[]
    def run(trial,previous,index,pause=0):
        remaining=300-(time.monotonic()-start);assert remaining>30,'QA budget exhausted'
        stage,c=session(trial,previous,index,True,pause,remaining);stages.append(str(stage));assert c['status']=='complete';return stage
    continuous=out/'uninterrupted';resumed=out/'resumed';trial_config(continuous,True);trial_config(resumed,True)
    run(continuous,None,1);first=run(resumed,None,1,18)
    # Exercise continuation rejection without touching committed source evidence.
    import copy
    import tempfile
    with tempfile.TemporaryDirectory(prefix='cmpe401-ap-guard-') as temp:
        base=Path(temp);fake_trial=base/'trial';fake_trial.mkdir();(fake_trial/'fit').mkdir();fake_session=base/'session';fake_session.mkdir()
        for path in (resumed/'fit').iterdir():(fake_trial/'fit'/path.name).symlink_to(path)
        (fake_trial/'config.json').symlink_to(resumed/'config.json')
        cfg=json.loads((first/'config.json').read_text());cfg['trial_output']=str(fake_trial);save(fake_session/'config.json',cfg)
        control=json.loads((first/'control.json').read_text());control['config_sha256']=sha(fake_session/'config.json');result=json.loads((first/'result.json').read_text())
        def reject(c,r):
            save(fake_session/'control.json',c);save(fake_session/'result.json',r)
            try:continuation(fake_trial,fake_session,True)
            except AssertionError:return
            raise AssertionError('Unsafe continuation accepted')
        failed=copy.deepcopy(control);failed['status']='failed';reject(failed,result)
        signal_pause=copy.deepcopy(result);signal_pause.update(continuation_allowed=False,reason='signal');reject(control,signal_pause)
        state=json.loads((resumed/'fit/state.json').read_text());checkpoint=fake_trial/'fit'/state['checkpoint_file'];checkpoint.unlink();checkpoint.write_bytes(b'corrupt');reject(control,result)
    run(resumed,first,2)
    a=np.load(continuous/'fit/final-variables.npz');b=np.load(resumed/'fit/final-variables.npz');assert a.files==b.files
    for key in a.files:np.testing.assert_allclose(a[key],b[key],atol=1e-6,rtol=1e-5)
    r=json.loads((resumed/'fit/result.json').read_text());assert r['status']=='complete' and r['dropout_generators']==9
    save(out/'result.json',{'status':'complete','qa':True,'cross_session_agreement':True,'continuation_guard_checks_passed':True,'dropout_generators':9,'stage_outputs':stages,'qa_seconds_used':time.monotonic()-start,'official_test_scored':False})


def main():
    global OWN_PRODUCTION
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--qa',action='store_true');parser.add_argument('--worker',action='store_true');parser.add_argument('--part',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--pause-steps',type=int,default=0);parser.add_argument('--stop-at',type=float);args=parser.parse_args();out=args.output.resolve()
    if args.part:core.training_part(out,'fit','AP',args.resume,args.pause_steps,args.stop_at);return
    if args.worker:worker(out,args.stop_at);return
    assert not out.exists(),'Refusing to overwrite an existing trial'
    if args.qa:qa_run(out);print(out/'result.json');return
    # Require the actual affected real-process E2E receipt before production.
    candidates=sorted((ROOT/'outputs').glob('forda-ap-followup-qa-*/e2e-receipt.json'));assert candidates,'Missing affected AP E2E'
    qa=candidates[-1];assert json.loads(qa.read_text())['passed']
    qa_cfg=json.loads((qa.parent/'resumed/config.json').read_text())
    for name,digest in qa_cfg['source_sha256'].items():assert sha(name)==digest,'Source changed since affected E2E'
    cfg=trial_config(out,False);OWN_PRODUCTION=True;used=0.;previous=None;stages=[];signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    for index in range(1,cfg['max_sessions']+1):
        if STOP:break
        window=min(cfg['session_seconds'],cfg['aggregate_fit_seconds']-used);assert window>30
        stage,control=session(out,previous,index,window=window);used+=control['wall_seconds'];stages.append(str(stage))
        if control['status']!='complete':
            save(out/'result.json',{'status':'partial','reason':'session_failed_or_interrupted','control':control,'supervised_seconds':used,'stage_outputs':stages,'official_test_scored':False});raise SystemExit(1)
        r=json.loads((stage/'result.json').read_text())
        if r['training_status']=='complete':
            result=json.loads((out/'fit/result.json').read_text());save(out/'result.json',{**result,'qa':False,'supervised_seconds':used,'stage_outputs':stages,'historical_AP_config_sha256':sha(ROOT/'outputs/forda-study-20261015/AP/config.json')});print(json.dumps({k:v for k,v in json.loads((out/'result.json').read_text()).items() if k!='history'},indent=2));return
        continuation(out,stage);previous=stage
        save(out/'result.json',{'status':'partial','reason':'healthy_session_window','supervised_seconds':used,'stage_outputs':stages,'official_test_scored':False})
    save(out/'result.json',{'status':'partial','reason':'user_stop' if STOP else 'fixed_two_session_budget','supervised_seconds':used,'stage_outputs':stages,'official_test_scored':False});raise SystemExit(1)


if __name__=='__main__':
    try:main()
    finally:
        # The standalone production launcher leaves a cached report even at a cap/failure.
        if OWN_PRODUCTION:
            target=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if (target/'config.json').exists():
                from report_forda_ap_followup import report
                report(target,update_handoff=True)
