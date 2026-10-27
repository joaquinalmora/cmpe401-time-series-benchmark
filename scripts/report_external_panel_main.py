"""Cached development report; never load models, raw data or final values."""
import argparse,hashlib,json,math,statistics
from pathlib import Path


def report(prepared,output):
    prepared,output=Path(prepared).resolve(),Path(output).resolve()
    if (output/'summary.json').exists() or (output/'summary.md').exists():raise ValueError('Report already exists; retain original evidence')
    m=json.loads((prepared/'manifest.json').read_text());r=json.loads((prepared/'result.json').read_text());state=json.loads((prepared/'ledger/state.json').read_text())
    groups={};all_costs={a:[] for a in ['M','MiniRocket','FCN']}
    for data in ['FordB','Wafer','ECG200']:
        groups[data]={}
        for arm in ['M','MiniRocket','FCN']:
            indexed=[(i,row) for i,row in enumerate(r['results']) if row['dataset']==data and row['model']==arm]
            if not indexed:continue
            rows=[row for _,row in indexed];controls=[r['receipts'][i] for i,_ in indexed]
            if len({row['seed'] for row in rows})!=len(rows) or any(row['test_scored'] or row['status']!='complete' for row in rows):raise ValueError('Duplicate or invalid completed development receipt')
            balanced=[row['development']['balanced_accuracy'] for row in rows];accuracy=[row['development']['accuracy'] for row in rows];costs=[row['wall_seconds'] for row in rows]
            if any(not math.isfinite(v) for v in balanced+accuracy+costs):raise ValueError('Nonfinite report input')
            groups[data][arm]=dict(seeds=[row['seed'] for row in rows],count=len(rows),mean_balanced_accuracy=statistics.mean(balanced),sample_sd_balanced_accuracy=statistics.stdev(balanced) if len(rows)>1 else None,mean_accuracy=statistics.mean(accuracy),sample_sd_accuracy=statistics.stdev(accuracy) if len(rows)>1 else None,median_worker_wall_seconds=statistics.median(costs),median_supervised_wall_seconds=statistics.median(row['wall_seconds'] for row in controls),max_sampled_rss_bytes=max(row['peak_tree_rss_bytes'] for row in controls),seed_results=rows)
            all_costs[arm].extend(costs)
    complete=r['status']=='complete' and r['completed']==27 and all(groups[d][a]['count']==3 for d in groups for a in ['M','MiniRocket','FCN'])
    screen=dict(status='not_computed_partial')
    if complete:
        margins={d:groups[d]['MiniRocket']['mean_balanced_accuracy']-groups[d]['FCN']['mean_balanced_accuracy'] for d in groups}
        within=sum(v>=-.02 or math.isclose(v,-.02,rel_tol=0,abs_tol=1e-12) for v in margins.values())
        ratio=statistics.median(all_costs['FCN'])/statistics.median(all_costs['MiniRocket'])
        screen=dict(status='computed_descriptive_only',within_margin_tasks=within,balanced_accuracy_differences=margins,median_worker_cost_ratio_FCN_over_MiniRocket=ratio,passed=within>=2 and ratio>=5,comparison_is_not_equivalence_or_test_superiority=True,cost_definition='median full per-worker wall including imports, fitting, development prediction, serialization and reload; all9fits perarm')
    value=dict(status=r['status'],mode=m.get('mode','exploratory_development_only'),planned=27,completed=r['completed'],groups=groups,screen=screen,test_scored=False,charged_seconds=state['heavy_process_wall_seconds_used'],seconds_cap=7200,provenance_bridges=m.get('provenance_bridges',[]),independent_final_performance=False)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'summary.json').open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    lines=['# External development panel — October20overnight','','**'+r['status'].upper()+f": {r['completed']}/27fits.** FordB/Wafer/ECG200 officialTRAIN-only fitting/development splits; allTEST/final sets remain closed. All results below are exploratory development, not independent test performance.",'','| Dataset | Method | Seeds | Balanced accuracy mean ± sampleSD | Accuracy mean | Median worker seconds | Median supervised seconds | Peak sampled MB |','|---|---|---:|---:|---:|---:|---:|---:|']
    for data,arms in groups.items():
        for arm,g in arms.items():
            sd='NA' if g['sample_sd_balanced_accuracy'] is None else f"{100*g['sample_sd_balanced_accuracy']:.2f}"
            lines.append(f"| {data} | {arm} | {g['count']} | {100*g['mean_balanced_accuracy']:.2f} ± {sd} | {100*g['mean_accuracy']:.2f}% | {g['median_worker_wall_seconds']:.3f} | {g['median_supervised_wall_seconds']:.3f} | {g['max_sampled_rss_bytes']/1e6:.1f} |")
    lines+=['','Balanced-accuracy values are percentages. SampleSD is variation over three initialization/transform seeds on one fixed split, not subject-level uncertainty. Task sizes are not pooled.','']
    if complete:
        lines +=[f"Prespecified descriptive screen **{'PASSED' if screen['passed'] else 'FAILED'}**: MiniRocket within2balancedpercentagepoints ofFCN on{within}/3tasks; median full-worker FCN/MiniRocket cost ratio{ratio:.3f}× (required≥5×). This is not an equivalence or significance claim and does not authorize TEST scoring. Cost includes cold imports/compilation, prediction, save and reload, not just optimization. Supervised costs are also shown.",'']
    else:lines+=['The full-panel screen was not computed on this partial run. Missing fits are not zero scores. No retries, substitutions or extra tuning are authorized by this report.','']
    lines+=['## Evidence and limits','',f"New immutable7200second ledger currently charges{value['charged_seconds']:.3f}seconds, including conservative90second setup/QA. A separate reporting debit/ending verification may follow. CPU2/sampled3GB; all stages use owned-process supervision, fixed individual caps and08:45October21Vancouver cutoff. The prior5400second pilot/timings/QA are retained, not reset. Every scientific fit starts fresh, with no timing-weight transfer.",'','[Full per-seed metrics, histories/selected epochs/alphas and receipts](summary.json). New output retains model/checkpoint, selected-epoch prediction reload checks, development prediction arrays and split IDs for each completed fit. The new wrapper isolates numba caches. Frozen fitting code, data/splits/recipes/order and full numerical versions are preserved. The new manifest documents an exactcertifi-only requirements-lock change with both archived/current hashes; numerical packages/source remain unchanged and fitting is offline.','', 'Wafer is imbalanced (97/1000minority in suppliedTRAIN), so balanced accuracy and per-class recall matter. ECG200development has only20rows, giving coarse, unstable estimates. These are row-disjoint development partitions; subject/machine independence and near-duplicate absence are not established. Only exact cross-split feature duplicates were audited. Three tasks/three seeds do not establish broad superiority or SOTA. All historical FordA/weather finals and human/YOLO materials remain unchanged.','', '## Per-seed selection','', '| Dataset | Method | Seed | Balanced accuracy | Accuracy | Selected epoch / alpha | Worker seconds |','|---|---|---:|---:|---:|---:|---:|']
    for row in r['results']:
        selected=row['alpha'] if row['model']=='MiniRocket' else row['best_epoch']
        lines.append(f"| {row['dataset']} | {row['model']} | {row['seed']} | {100*row['development']['balanced_accuracy']:.4f}% | {100*row['development']['accuracy']:.4f}% | {selected} | {row['wall_seconds']:.3f} |")
    lines+=['','No final inference, new grid, recipe changes, publication or submission follows automatically. Astra cached outcome audit is recorded separately after completion.']
    with (output/'summary.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();report(a.prepared,a.output)
