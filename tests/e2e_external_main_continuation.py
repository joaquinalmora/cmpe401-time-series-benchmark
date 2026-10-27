"""Actual subprocess continuation: retain prefix, merge27, reuse same ledger."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]

def run():
    with tempfile.TemporaryDirectory(prefix='external-continuation-') as tmp:
        output=Path(tmp)/'receipt'
        command=[sys.executable,'-B',str(ROOT/'scripts/continue_external_panel_main.py'),'fixture','--output',str(output)]
        done=subprocess.run(command,capture_output=True,text=True);assert done.returncode==0,done.stderr
        r=json.loads((output/'fixture-summary.json').read_text())
        assert r['status']=='complete' and r['completed']==27 and r['new_workers_launched']==26
        assert r['retained_prefix_unchanged'] and r['same_ledger'] and r['ledger_reconciled']
        assert r['new_fit_order']==[f'{s}-{d}-{a}' for s in [401,402,403] for d in ['FordB','Wafer','ECG200'] for a in ['M','MiniRocket','FCN']][1:]
        assert subprocess.run(command,capture_output=True).returncode!=0
        return dict(status='passed',mode='synthetic_owned_process_continuation',checks=['retained prefix never respawned or changed','26new actual subprocesses merge into27results','same ledger/cap and reconciled accounting','original order and overwrite refusal'],command='.venv/bin/python -B tests/e2e_external_main_continuation.py')

if __name__=='__main__':
    result=run()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
