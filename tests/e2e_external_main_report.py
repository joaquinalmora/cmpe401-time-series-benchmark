"""Known synthetic per-seed outcomes through the cached public report CLI."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]

def run():
    with tempfile.TemporaryDirectory(prefix='external-report-synthetic-') as tmp:
        tmp=Path(tmp);prepared=tmp/'prepared';prepared.mkdir();(prepared/'ledger').mkdir()
        (prepared/'manifest.json').write_text(json.dumps(dict(mode='synthetic_report_fixture',seconds_cap=7200)))
        results=[];receipts=[]
        for seed in [401,402,403]:
            for data in ['FordB','Wafer','ECG200']:
                for arm,value,cost in [('M',.5,5.),('MiniRocket',.9,2.),('FCN',.91,20.)]:
                    results.append(dict(status='complete',seed=seed,dataset=data,model=arm,wall_seconds=cost,test_scored=False,reload_verified=True,development=dict(balanced_accuracy=value+.01*(seed-401),accuracy=value+.01*(seed-401),confusion=[[5,0],[0,5]],class_recall=[1.,1.]),train_count=40,development_count=10,parameters=5,best_epoch=2,alpha=1.))
                    receipts.append(dict(status='complete',wall_seconds=cost+.1,peak_tree_rss_bytes=100000000))
        result=dict(status='complete',completed=27,results=results,receipts=receipts);(prepared/'result.json').write_text(json.dumps(result));(prepared/'ledger/state.json').write_text(json.dumps(dict(heavy_process_wall_seconds_used=300.)))
        output=tmp/'report';cmd=[sys.executable,'-B',str(ROOT/'scripts/report_external_panel_main.py'),'--prepared',str(prepared),'--output',str(output)]
        done=subprocess.run(cmd,capture_output=True,text=True);assert done.returncode==0,done.stderr
        report=json.loads((output/'summary.json').read_text());assert report['mode']=='synthetic_report_fixture' and report['completed']==27
        assert report['screen']['within_margin_tasks']==3 and report['screen']['median_worker_cost_ratio_FCN_over_MiniRocket']==10 and report['screen']['passed']
        assert abs(report['groups']['FordB']['MiniRocket']['mean_balanced_accuracy']-.91)<1e-12
        assert abs(report['groups']['FordB']['MiniRocket']['sample_sd_balanced_accuracy']-.01)<1e-12
        assert subprocess.run(cmd,capture_output=True).returncode!=0
        result.update(status='partial',completed=18,results=results[:18],receipts=receipts[:18]);(prepared/'result.json').write_text(json.dumps(result))
        done=subprocess.run(cmd[:-1]+[str(tmp/'partial-report')],capture_output=True,text=True);assert done.returncode==0,done.stderr
        partial=json.loads((tmp/'partial-report/summary.json').read_text());assert partial['screen']['status']=='not_computed_partial'
        return dict(status='passed',mode='synthetic_cached_report_only',checks=['known means and sample SD across3seeds','known balanced-accuracy/cost screen','partial results cannot pass full-panel screen','report overwrite refusal'],command='.venv/bin/python -B tests/e2e_external_main_report.py')

if __name__=='__main__':
    result=run()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
