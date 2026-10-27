"""Cached-only one-time 2025 weather transfer report; no model execution."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_weather_transfer import sha,verify,write,calendar_bootstrap,DATA
ROOT=Path(__file__).resolve().parents[1]


def report(output,qa=False):
    cfg=json.loads((output/'config.json').read_text());result=json.loads((output/'result.json').read_text());assert result['status']=='complete' and result['stage']=='assess' and result['qa']==qa;control=json.loads((output/'control.json').read_text());assert control['status']=='complete' and control['config_sha256']==sha(output/'config.json')
    fp=Path(cfg['assessment_freeze']);assert sha(fp)==result['assessment_freeze_sha256']==cfg['assessment_freeze_sha256'];frozen=json.loads(fp.read_text());verify(frozen['source_sha256']);assert sha(output/'targets.npz')==result['targets_sha256']
    with np.load(output/'targets.npz') as d:times=d['target_time_ns'];truth=d['truth']
    assert set(result['prediction_files'])=={'C1','B0','ridge','persistence','daily_seasonal'}
    if not qa:
        claim=json.loads((ROOT/'outputs/weather-transfer-2025.claim').read_text());assert claim['output']==str(output) and claim['config_sha256']==sha(output/'config.json') and claim['assessment_freeze_sha256']==sha(fp)
        assert sha(frozen['ridge'])==frozen['ridge_sha256'] and sha(frozen['ridge_result'])==frozen['ridge_result_sha256']
        with np.load(DATA/'prepared-data.npz') as data:
            np.testing.assert_array_equal(times,data['target_time_ns']);np.testing.assert_array_equal(truth,data['target_temperature'])
    predictions={};metrics={};monthly={};dates=pd.to_datetime(times)
    for name,receipt in result['prediction_files'].items():
        assert sha(receipt['path'])==receipt['sha256']
        with np.load(receipt['path']) as d:np.testing.assert_array_equal(d['target_time_ns'],times);pred=d['prediction'].copy()
        assert len(pred)==len(truth) and np.isfinite(pred).all();predictions[name]=pred;error=pred-truth;metrics[name]={'mae':float(np.mean(np.abs(error))),'rmse':float(np.sqrt(np.mean(error**2))),'bias_prediction_minus_truth':float(np.mean(error))};monthly[name]={str(month):{'count':int(np.sum(dates.month==month)),'mae':float(np.mean(np.abs(error[dates.month==month])))} for month in sorted(set(dates.month))}
    contrast=calendar_bootstrap(times,np.abs(predictions['C1']-truth)-np.abs(predictions['ridge']-truth),**{'replicates':frozen['bootstrap']['replicates'],'seed':frozen['bootstrap']['seed'],'days':frozen['bootstrap']['calendar_block_days']})
    out=output/'cached-report' if qa else ROOT/'reports/weather-transfer-2025-20261015';out.mkdir(exist_ok=True)
    saved={'qa_synthetic':qa,'scope':'one-time frozen2025same-station later-period transfer; no retuning','count':len(truth),'first_target':str(dates[0]),'last_target':str(dates[-1]),'metrics_celsius':metrics,'monthly':monthly,'primary_C1_minus_ridge_MAE':contrast,'supervised_wall_seconds':control['wall_seconds'],'peak_tree_rss_bytes':control['peak_tree_rss_bytes'],'selected_ridge_alpha':frozen['selected_alpha'],'assessment_freeze_sha256':sha(fp),'historical_finals_untouched':True,'period2026_reserved':True}
    write(out/'results.json',saved);write(out/'verification.json',{'passed':True,'no_model_execution':True,'target_timestamp_alignment_all_five':True,'all_prediction_hashes_verified':True,'config_freeze_sources_verified':True,'prediction_files':result['prediction_files'],'targets_sha256':result['targets_sha256']})
    text=['# Frozen2025weather transfer','',f"Completed {len(truth)} common12-hour targets, {dates[0]} through {dates[-1]}. All values are degreesCelsius. Ridgealpha{frozen['selected_alpha']} was selected on2014development before2025assessment.",'','| Recipe | MAE | RMSE | Bias (prediction−truth) |','| --- | ---: | ---: | ---: |']
    for name,m in metrics.items():text.append(f"| {name} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['bias_prediction_minus_truth']:+.4f} |")
    lo,hi=contrast['interval95'];text+=['',f"Primary C1−ridgeMAE: {contrast['paired_mean']:+.4f};14-calendar-day moving-block95%interval [{lo:+.4f}, {hi:+.4f}],2000resamples/seed419. An interval crossing zero is inconclusive. Negative values favorC1.",'',f"Inference supervisedwall{control['wall_seconds']:.2f}s; sampledpeak{control['peak_tree_rss_bytes']/1e9:.3f}GB. Ridgepreparation and QA are separately recorded in the shared ledger.",'','Same documented station/laterperiod, with original2009–2013normalization and frozen neuralweights. Instrumentation/temporal shift can contribute; this does not isolate climatechange or cross-station generalization. One exposed2025assessment, no retuning;2026 remains reserved. Historical weatherfinals remain unchanged. Monthly comparisons are descriptive, not extra selection criteria.','', '[Frozen method](../../docs/weather-2025-transfer-plan.md) · [Execution details](../../docs/weather-2025-transfer-execution.md) · [All results](results.json) · [Cached verification](verification.json).']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.5))
    for name in ['C1','B0','ridge','persistence','daily_seasonal']:
        months=sorted(int(m) for m in monthly[name]);ax.plot(months,[monthly[name][str(m)]['mae'] for m in months],marker='o',markersize=3,label=name)
    ax.set(xlabel='Target month',ylabel='MAE (°C)',title='Synthetic QA only' if qa else 'Frozen 2025 same-station transfer');ax.set_xticks(months);ax.legend(ncol=3,frameon=False);ax.grid(alpha=.2);fig.tight_layout()
    for extension in ['png','svg']:fig.savefig(out/('monthly-mae.'+extension),dpi=160)
    plt.close(fig);text+=['','![Monthly descriptive errors](monthly-mae.png)']
    if qa:text.insert(2,'Synthetic QA fixtures only; these are not scientific outcomes.')
    (out/'summary.md').write_text('\n'.join(text)+'\n');print(json.dumps(saved));return saved


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');args=p.parse_args();report(args.output.resolve(),args.qa)
