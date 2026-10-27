"""Actual subprocess queue/ledger integration on synthetic receipts only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]


def run():
    with tempfile.TemporaryDirectory(prefix='external-main-synthetic-') as tmp:
        tmp=Path(tmp);env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        command=[sys.executable,'-B',str(ROOT/'scripts/run_external_panel_main.py'),'fixture','--output',str(tmp/'complete')]
        done=subprocess.run(command,env=env,capture_output=True,text=True);assert done.returncode==0,done.stderr
        result=json.loads((tmp/'complete/fixture-summary.json').read_text())
        assert result['status']=='complete' and result['completed']==27
        assert result['mode']=='synthetic_queue_only' and result['real_arrays_read'] is False
        assert result['fit_order']==[f'{seed}-{dataset}-{model}' for seed in [401,402,403] for dataset in ['FordB','Wafer','ECG200'] for model in ['M','MiniRocket','FCN']]
        assert result['ledger_reconciled'] and result['owned_workers_ended'] and result['max_concurrent_workers']==1
        assert subprocess.run(command,env=env,capture_output=True).returncode!=0
        failed=subprocess.run(command[:-1]+[str(tmp/'failure'),'--fail-index','1'],env=env,capture_output=True,text=True)
        assert failed.returncode==0,failed.stderr
        result=json.loads((tmp/'failure/fixture-summary.json').read_text())
        assert result['status']=='partial' and result['completed']==1 and result['stages_launched']==2
        assert result['no_automatic_retry'] and result['ledger_reconciled'] and result['owned_workers_ended']
        stopped=subprocess.run(command[:-1]+[str(tmp/'stopped'),'--stop-after','1'],env=env,capture_output=True,text=True)
        assert stopped.returncode==0,stopped.stderr
        result=json.loads((tmp/'stopped/fixture-summary.json').read_text())
        assert result['status']=='partial' and result['completed']==1 and result['stages_launched']==1
        assert result['reason']=='user_stop' and result['owned_workers_ended']
        absent=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_external_panel_main.py'),'run','--prepared',str(tmp/'missing')],env=env,capture_output=True,text=True)
        assert absent.returncode!=0 and 'activation' in absent.stderr.lower()
        return dict(status='passed',mode='synthetic_process_queue_only',checks=['27ordered actual subprocess stages under shared owned supervisor','one worker at a time and owned exits','immutable ledger reconciles and overwrite refuses','failure stops remaining queue without retry','missing activation refuses before any fit'],command='.venv/bin/python -B tests/e2e_external_main.py')


if __name__=='__main__':
    result=run()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
