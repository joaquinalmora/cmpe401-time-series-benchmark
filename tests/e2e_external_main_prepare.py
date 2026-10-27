"""Relocated metadata-only freeze and scoped activation, never load arrays."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,os,shutil,subprocess,sys,tempfile,shlex
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def run():
    from run_external_panel_main import FILES
    with tempfile.TemporaryDirectory(prefix='external-main-metadata-') as tmp:
        tmp=Path(tmp);root=tmp/'course/time-series-benchmark';root.mkdir(parents=True)
        for name in FILES:
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
        prior=root/'outputs/external-panel-20261018';prior.mkdir(parents=True)
        lock=root/'requirements.lock.txt';lock.write_text('numpy==2.5.3\ncertifi==2026.10.19\n')
        archived=prior/'code-snapshot/07-requirements.lock.txt';archived.parent.mkdir();archived.write_text('numpy==2.5.3\ncertifi==2026.7.22\n')
        old_sources={str(lock):hashlib.sha256(archived.read_bytes()).hexdigest()}
        (prior/'source-snapshot.json').write_text(json.dumps(old_sources))
        (root/'requirements-minirocket.lock.txt').write_text('numpy==2.5.3 \\\n    --hash=sha256:synthetic\ncertifi==2026.10.19 \\\n    --hash=sha256:synthetic\n')
        for name in ['.venv','.venv-minirocket']:
            python=root/name/'bin/python';python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' "$@"\n');python.chmod(0o755)
        gate=dict(costs=[dict(dataset=d,model=a,conservative_per_fit_seconds=1.,individual_pass=True) for d in ['FordB','Wafer','ECG200'] for a in ['M','MiniRocket','FCN']],conservative_remaining_panel_seconds=117.,all_individual_fit_caps_pass=True)
        (prior/'feasibility-gate.json').write_text(json.dumps(gate));(prior/'result.json').write_text(json.dumps(dict(status='partial',reason='feasibility_gate_failed')))
        for d in ['FordB','Wafer','ECG200']:
            data=root/f'data/{d}_TRAIN.tsv';data.parent.mkdir(exist_ok=True);data.write_bytes(b'not-numerical')
            for a in ['M','MiniRocket','FCN']:
                folder=prior/f'{d}-{a}-timing';folder.mkdir()
                cfg=dict(fit=dict(dataset=d,model=a,seed=401,timing=True,train_path=str(data),train_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),versions={'numpy':'2.5.3'}),source_sha256=old_sources)
                (folder/'config.json').write_text(json.dumps(cfg));(folder/'control.json').write_text(json.dumps(dict(status='complete',config_sha256=hashlib.sha256((folder/'config.json').read_bytes()).hexdigest())))
                (folder/'fit').mkdir();(folder/'fit/result.json').write_text(json.dumps(dict(status='complete',timing_only=True,test_scored=False,development_accuracy_computed=False)))
        qa=prior.parent/'qa';qa.mkdir();(qa/'config.json').write_text(json.dumps(dict(source_sha256={})))
        (qa/'control.json').write_text(json.dumps(dict(status='complete',config_sha256=hashlib.sha256((qa/'config.json').read_bytes()).hexdigest())))
        (qa/'result.json').write_text(json.dumps(dict(status='complete')))
        blocker=tmp/'blocker';blocker.mkdir();(blocker/'sitecustomize.py').write_text("import sys\nclass Block:\n def find_spec(self, fullname,path=None,target=None):\n  if fullname.split('.')[0] in ('numpy','tensorflow','keras','sktime','torch'):raise RuntimeError('No numerical imports in preparation')\nsys.meta_path.insert(0,Block())\n")
        env=dict(os.environ,PYTHONPATH=str(blocker),PYTHONDONTWRITEBYTECODE='1');prepared=root/'outputs/main';now=datetime.now(timezone.utc);deadline=(now+timedelta(hours=3)).isoformat()
        command=[sys.executable,'-B',str(root/'scripts/run_external_panel_main.py'),'prepare','--prior',str(prior),'--qa',str(qa),'--output',str(prepared),'--hard-stop',deadline]
        done=subprocess.run(command,env=env,capture_output=True,text=True);assert done.returncode==0,done.stderr
        m=json.loads((prepared/'manifest.json').read_text());assert len(m['fits'])==27 and m['seconds_cap']==7200 and not (prepared/'ledger').exists()
        assert m['provenance_bridges'][0]['only_changed_package']=='certifi'
        lock.write_text('numpy==different\ncertifi==2026.10.19\n')
        bad=command.copy();bad[bad.index(str(prepared))]=str(root/'outputs/refused')
        assert subprocess.run(bad,env=env,capture_output=True).returncode!=0
        lock.write_text('numpy==2.5.3\ncertifi==2026.10.19\n')
        assert subprocess.run(command,env=env,capture_output=True).returncode!=0
        activation=prepared/'test.json';request=dict(authorized=True,scope='external-development-panel-main',authorized_at=now.isoformat(),expires_at=(now+timedelta(hours=1)).isoformat(),hard_stop_at=deadline,manifest_sha256=hashlib.sha256((prepared/'manifest.json').read_bytes()).hexdigest(),seconds_cap=7200,cpu_threads=2,sampled_memory_bytes=3000000000,ledger=str(prepared.resolve()/'ledger'),user_instruction='Synthetic activation')
        check=[sys.executable,'-B',str(root/'scripts/run_external_panel_main.py'),'check-activation','--prepared',str(prepared),'--activation',str(activation)]
        activation.write_text(json.dumps(request));done=subprocess.run(check,env=env,capture_output=True,text=True);assert done.returncode==0,done.stderr
        for key,value in [('scope','old-pilot'),('seconds_cap',14400),('cpu_threads',4),('manifest_sha256','wrong'),('expires_at',(now-timedelta(seconds=1)).isoformat())]:
            wrong=dict(request);wrong[key]=value;activation.write_text(json.dumps(wrong));assert subprocess.run(check,env=env,capture_output=True).returncode!=0,key
        activation.write_text(json.dumps(request));(prepared/'activation-consumed.json').write_text('{}');assert subprocess.run(check,env=env,capture_output=True).returncode!=0
        return dict(status='passed',mode='synthetic_metadata_only',checks=['27fixed recipes prepared without numerical imports','prior preflight source/control/input hashes required','new7200sledger not old5400s reset','activation scope/resources/expiry/hash/consumption refusal'],command='.venv/bin/python -B tests/e2e_external_main_prepare.py')


if __name__=='__main__':
    result=run()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
