"""Verify cached development reference receipts; never fits or loads a model."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'reports/forda-references-20261015'
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(ROOT/'outputs/reference-report-mpl'))
import numpy as np


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_inputs():
    audit=json.loads((ROOT/'reports/data-audit.json').read_text())
    raw_record,=[row for row in audit['files'] if row['path']=='data/forda/FordA_TRAIN.tsv']
    protocol=json.loads((ROOT/'reports/evaluation-protocol-receipt.json').read_text())
    checks=[(ROOT/raw_record['path'],raw_record['sha256']),(ROOT/'outputs/protocol-20260926T181423583378Z/protocol-data.npz',protocol['derivative_sha256'])]
    for path,expected in checks:
        if digest(path)!=expected:raise ValueError('Frozen reference input mismatch: '+str(path.relative_to(ROOT)))
    return {'raw_TRAIN_sha256':raw_record['sha256'],'split_sha256':protocol['derivative_sha256'],'frozen_input_hashes_verified':True}


def main():
    frozen_inputs=verify_frozen_inputs()
    raw=np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv',delimiter='\t');split=np.load(ROOT/'outputs/protocol-20260926T181423583378Z/protocol-data.npz');ids=split['forda_validation'];labels=(raw[ids,0]==1).astype(int)
    assert len(ids)==721 and len(split['forda_train'])==2880 and not set(ids)&set(split['forda_train'])
    shared=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text());active=shared['active_stage']['output'] if shared['active_stage'] else None
    records=[];verified=[];predictions={}
    for family in ['M','MiniRocket','FCN']:
        for seed in [401,402,403]:
            historical=family=='M' and seed==401
            out=ROOT/'outputs/forda-study-20261015/M' if historical else ROOT/f'outputs/forda-minirocket-{seed}-20261015' if family=='MiniRocket' else ROOT/f'outputs/forda-{family.lower()}-{seed}-20261015'
            record={'family':family,'seed':seed,'output':str(out.relative_to(ROOT)),'historical_reuse':historical}
            if not (out/'control.json').exists():
                record['status']='running' if active==str(out) else 'pending';records.append(record);continue
            control=json.loads((out/'control.json').read_text());record.update(status=control['status'],wall_seconds=control['wall_seconds'],peak_tree_rss_bytes=control['peak_tree_rss_bytes'])
            if control['status']!='complete':records.append(record);continue
            folder=out if historical else out/'fit';r=json.loads((folder/'result.json').read_text());assert r['status']=='complete' and not r['qa'] if historical else r['status']=='complete'
            assert not r['official_test_scored']
            cfg=json.loads((out/'config.json').read_text())
            if not historical:assert digest(out/'config.json')==control['config_sha256']
            binding=cfg['bindings'] if historical else cfg
            split_key='protocol_sha256' if historical else 'split_sha256'
            if binding['raw_train_sha256']!=frozen_inputs['raw_TRAIN_sha256'] or binding[split_key]!=frozen_inputs['split_sha256']:
                raise ValueError('Frozen reference run binding mismatch: '+str(out.relative_to(ROOT)))
            path=folder/('predictions.npz' if family=='MiniRocket' else 'development-predictions.npz' if historical else 'selected-predictions.npz')
            if historical:
                original=json.loads((ROOT/'reports/forda-study-20261015-verification.json').read_text())['evidence_sha256']
                expected,=[value for name,value in original.items() if name.endswith('/outputs/forda-study-20261015/M/development-predictions.npz')]
            else:expected=r['prediction_sha256' if family=='MiniRocket' else 'selected_predictions_sha256']
            assert digest(path)==expected,'prediction cache digest differs from its original receipt'
            p=np.load(path)
            np.testing.assert_array_equal(p['row_id'] if family=='MiniRocket' else p['original_train_row'],ids);np.testing.assert_array_equal(p['labels'],labels)
            if family=='MiniRocket':
                fitted=np.load(folder/'fitted-arrays.npz');assert fitted['classes'].tolist()==[0,1] and np.isfinite(p['margin']).all();prediction=np.where(p['margin']>0,fitted['classes'][1],fitted['classes'][0]);np.testing.assert_array_equal(prediction,p['prediction']);assert r['features']==9996 and digest(folder/'model.joblib')==r['model_sha256']
                record.update(selected_alpha=r['selected_alpha'],features=9996,components_fit_seconds=r['fit_seconds'],compilation_cache_present_at_launch=cfg['numba_cache_existed_before_stage'],development_cross_entropy=None)
            else:
                probability=p['probabilities'];assert probability.shape==(721,2) and np.isfinite(probability).all();np.testing.assert_allclose(probability.sum(1),1,atol=1e-6);prediction=probability.argmax(1)
                ce=float(-np.log(np.clip(probability[np.arange(721),labels],1e-7,1)).mean());assert abs(ce-r['development_cross_entropy'])<1e-7
                snapshot=json.loads((out/'selection-freeze.json').read_text())['snapshot'] if historical else r['selected_snapshot']
                assert digest(folder/snapshot['checkpoint_file'])==snapshot['checkpoint_sha256'] and digest(folder/snapshot['variables_file'])==snapshot['variables_sha256']
                history=r['history'];selected=min(history,key=lambda h:h['development_cross_entropy']);assert selected['epoch']==r['best_epoch'] and len(history)==r['completed_epochs']
                record.update(parameters=r['parameters'],development_cross_entropy=ce,completed_epochs=r['completed_epochs'],best_epoch=r['best_epoch'],early_stopped=r['early_stopped'],history=history)
            correct=int((prediction==labels).sum());confusion=np.bincount(labels*2+prediction,minlength=4).reshape(2,2);recall=np.diag(confusion)/confusion.sum(1)
            assert abs(correct/721-r['development_accuracy'])<1e-12
            record.update(development_correct=correct,development_count=721,development_accuracy=correct/721,development_balanced_accuracy=float(recall.mean()),class_recall=recall.tolist(),confusion=confusion.tolist(),prediction_sha256=digest(path))
            predictions[(family,seed)]=prediction;verified.append({'family':family,'seed':seed,'canonical_ID_labels_verified':True,'independent_counts_confusion_and_metric_verified':True,'selected_model_and_prediction_cache_hashes_verified':True,'source_output':str(out.relative_to(ROOT))});records.append(record)
    summary={}
    for family in ['M','MiniRocket','FCN']:
        complete=[r for r in records if r['family']==family and r['status']=='complete']
        summary[family]={'completed_seeds':[r['seed'] for r in complete],'all_predeclared_seeds_complete':len(complete)==3}
        if complete:summary[family].update(median_accuracy=float(np.median([r['development_accuracy'] for r in complete])),accuracy_range=[min(r['development_accuracy'] for r in complete),max(r['development_accuracy'] for r in complete)],median_supervised_wall_seconds=float(np.median([r['wall_seconds'] for r in complete])))
    paired=[]
    for family in ['MiniRocket','FCN']:
        for seed in [401,402,403]:
            if (family,seed) in predictions and ('M',seed) in predictions:
                a=predictions[('M',seed)]==labels;b=predictions[(family,seed)]==labels;paired.append({'family_vs_M':family,'seed':seed,'candidate_only_correct':int((~a&b).sum()),'M_only_correct':int((a&~b).sum()),'both_correct':int((a&b).sum()),'both_wrong':int((~a&~b).sum())})
    gates={}
    if summary['M']['all_predeclared_seeds_complete']:
        for family in ['MiniRocket','FCN']:
            if summary[family]['all_predeclared_seeds_complete']:
                delta=summary[family]['median_accuracy']-summary['M']['median_accuracy'];speed=summary['M']['median_supervised_wall_seconds']/summary[family]['median_supervised_wall_seconds'];gates[family]={'median_accuracy_delta':delta,'observed_complete_recipe_speed_ratio':speed,'practical_development_gate_passed':bool(delta>=.03 or (delta>=-.01 and speed>=5))}
    result={'scope':'Exploratory development only; no official TEST access or new final assessment','records':records,'summaries':summary,'paired_correctness_counts':paired,'practical_gates':gates,'active_output_at_report':active,'shared_used_seconds':shared['heavy_process_wall_seconds_used']}
    DEST.mkdir(exist_ok=True);(DEST/'results.json').write_text(json.dumps(result,indent=2)+'\n');(DEST/'verification.json').write_text(json.dumps({'passed':True,'completed_runs_verified':verified,'no_model_fit_or_forward':True,**frozen_inputs},indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4));colors=['#48627c','#298779','#c1842b']
    for i,(family,color) in enumerate(zip(['M','MiniRocket','FCN'],colors,strict=True)):
        complete=[r for r in records if r['family']==family and r['status']=='complete'];position=[i+(r['seed']-402)*.12 for r in complete]
        if complete:
            axes[0].scatter(position,[100*r['development_accuracy'] for r in complete],color=color,s=40);axes[1].scatter(position,[r['wall_seconds'] for r in complete],color=color,s=40)
            if len(complete)==3:
                axes[0].plot([i-.2,i+.2],[100*summary[family]['median_accuracy']]*2,color=color,linewidth=2);axes[1].plot([i-.2,i+.2],[summary[family]['median_supervised_wall_seconds']]*2,color=color,linewidth=2)
        else:axes[0].text(i,75,'pending',ha='center',fontsize=8)
    for ax in axes:ax.set_xticks([0,1,2],['M','MiniRocket','FCN']);ax.set_xlim(-.5,2.5);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylim(50,100);axes[0].set_ylabel('Development accuracy (%)');axes[1].set_yscale('log');axes[1].set_ylabel('Supervised wall seconds (log scale)');fig.suptitle('Declared recipe/seed comparison — same 721 development rows');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(DEST/('reference-comparison.'+ext),dpi=160)
    all_complete=all(s['all_predeclared_seeds_complete'] for s in summary.values())
    lines=['# FordA temporal references — October 15, 2026','',('All predeclared seeds are complete.' if all_complete else 'The reference sequence is in progress. Pending/partial runs are retained below; completed MiniRocket results do not make the comparison finished.'),'','| Recipe | Seed | Status | Correct / 721 | Accuracy | Supervised seconds | Peak GB | Selected epoch / alpha |','|---|---:|---|---:|---:|---:|---:|---|']
    for r in records:
        if r['status']=='complete':lines.append(f"| {r['family']} | {r['seed']} | complete | {r['development_correct']} | {r['development_accuracy']:.3%} | {r['wall_seconds']:.2f} | {r['peak_tree_rss_bytes']/1e9:.3f} | {r.get('best_epoch',r.get('selected_alpha'))} |")
        else:lines.append(f"| {r['family']} | {r['seed']} | {r['status']} | — | — | — | — | — |")
    mr=summary['MiniRocket'];comparison=(f"Three-seed median development accuracy: M {summary['M']['median_accuracy']:.3%}, MiniRocket {mr['median_accuracy']:.3%}, FCN {summary['FCN']['median_accuracy']:.3%}. FCN ranges from {summary['FCN']['accuracy_range'][0]:.3%} to {summary['FCN']['accuracy_range'][1]:.3%}; seeds401/403 reached the100-epoch ceiling with selected epochs91/98, while seed402 stopped at58 with selected epoch38. This is meaningful recipe sensitivity, not uniform convergence." if all_complete else "The three-seed comparison remains incomplete.");lines+=['',comparison+' All methods use the same canonical TRAIN-derived 2,880/721 split; official FordA TEST stays closed.','','![Accuracy and recorded compute](reference-comparison.png)','','MiniRocket uses 9,996 PPV features from a TRAIN-fitted seeded convolutional transform, then TRAIN-fitted scaling and ridge classification. Alpha 1,000 was selected at the upper endpoint of the declared grid for all three seeds; that fact is retained without expanding this completed search. Analytic leave-one-out selects ridge regularization conditional on the TRAIN-fitted feature map/scaler, not by refitting the entire pipeline. Development rows and labels never enter those fits. Margins are not probabilities, so no arbitrary sigmoid cross entropy is reported.','','The observed full MiniRocket jobs took 5.74–6.53 seconds with an existing compilation cache, including process setup, fitting, development prediction, export and reload checks. The initial two-process synthetic QA took 15.46 seconds overall; its first subprocess took 11.00 seconds, including a 6.23-second transform-fitting interval with any JIT work. Those measurements do not isolate compilation alone. Dependency download/install cost is separate. Historical M401 took 181.96 seconds. These are recorded complete-recipe costs on this Mac, with warm MiniRocket compilation, not hardware-independent algorithm benchmarks. Memory is a tradeoff: MiniRocket peaked at 1.33–1.56 GB versus historical M at approximately 0.50 GB.','','The M replications preserve its original model, batch8, Adam1e-4, max50epochs, patience10 and seed+epoch shuffle. FCN uses three Conv1D64/kernel3 + BatchNorm + ReLU blocks, time pooling and softmax, batch32/Adam1e-3, max100epochs, halved LR after10 non-improvements and stopping after20. These compare complete declared recipes rather than isolating architecture with optimization held fixed. Fresh initializations are used; no pilot weights transfer.','','Both model families passed a real uninterrupted-versus-cross-process-resume E2E, including BatchNorm/Adam/dropout, mid-epoch cursor, reduced LR and nonzero stopping counters. FCN feasibility used five warmups plus32timed real updates, checkpoint reload and721-row forwarding without accuracy selection; the conservative projection passed its1,200second gate. Every production run is supervised under CPU2/sampled3GB and the shared/family budgets. No failed or partial fit may be silently restarted.','','Three seeds describe initialization/transform sensitivity on this one exposed development split, not sampling uncertainty, independent confirmation or SOTA. Model selection and historical development exposure limit generalization claims. Paired correctness counts, per-class recalls/confusions, all completed learning histories and partial statuses are retained in results.json. The prespecified practical gate compares three-seed medians: at least three median accuracy points above M or within one point at five-times lower recorded complete-recipe cost; it is descriptive, not significance.']
    if gates:lines+=['','Prespecified three-seed gates: '+json.dumps(gates)]
    lines+=['','[MiniRocket protocol](../../docs/forda-minirocket.md) · [M/FCN protocol](../../docs/forda-reference-training.md) · [Runtime lock/provenance](../minirocket-environment-20261015.json) · [Cached verification](verification.json) · [All results and histories](results.json). Recreate this report without model work with `.venv/bin/python -B scripts/report_forda_references.py`.']
    (DEST/'summary.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'verified_completed_runs':len(verified),'all_seeds_complete':all_complete,'summary':summary,'gates':gates,'active_output':active}))


if __name__=='__main__':main()
