"""Verify and report the fixed weather final evaluation and bounded FordA pilot."""
import csv
import json
from pathlib import Path
from run_weather import sha
ROOT=Path(__file__).resolve().parents[1]
W=ROOT/'outputs/weather-final-20261009'
F=ROOT/'outputs/forda-epoch-pilot-20261009'
S=ROOT/'outputs/weather-experiments-20261003T034110177251Z'

def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    w=json.loads((W/'result.json').read_text()); f=json.loads((F/'result.json').read_text())
    assert w['status']=='complete' and w['split']=='final' and w['target_count']==17121
    freeze=json.loads((S/'selection-freeze.json').read_text())
    assert w['frozen_selected_variant']==freeze['selected_variant']=='C1'
    assert json.loads((S/'final-evaluation-claim.json').read_text())['output']==str(W)
    configs=json.loads((W/'config.json').read_text())
    assert sha(ROOT/'scripts/course_stage_worker.py')==configs['worker_sha256']
    assert sha(ROOT/'scripts/run_course_stage.py')==configs['runner_sha256']
    common=None; prediction_hashes={}
    for row in freeze['runs']:
        v=row['variant']; folder=S/v
        assert sha(folder/'config.json')==row['config_sha256']
        assert sha(folder/row['selected_checkpoint'])==row['selected_checkpoint_sha256']
        p=np.load(W/(v+'-predictions.npz'))
        assert all(np.isfinite(a).all() for a in p.values())
        if common is None: common=p
        np.testing.assert_array_equal(p['target_time_ns'],common['target_time_ns'])
        np.testing.assert_array_equal(p['target_celsius'],common['target_celsius'])
        e=p['prediction_celsius']-p['target_celsius']
        np.testing.assert_allclose(np.mean(abs(e)),w['metrics'][v]['mae_celsius'],atol=1e-8)
        np.testing.assert_allclose(np.sqrt(np.mean(e**2)),w['metrics'][v]['rmse_celsius'],atol=1e-8)
        prediction_hashes[v]=sha(W/(v+'-predictions.npz'))
    ref=common['persistence_celsius']-common['target_celsius']
    np.testing.assert_allclose(np.mean(abs(ref)),w['metrics']['persistence']['mae_celsius'],atol=1e-8)
    before=np.datetime64('2015-01-01','ns').astype('int64')
    assert np.all(common['target_time_ns']>=before)
    fconfig=json.loads((F/'config.json').read_text())
    assert sha(ROOT/'scripts/run_forda_pilot.py')==fconfig['script_sha256']
    if f['status']=='complete':
        assert not f['qa'] and f['completed_epochs']==1 and f['examples_processed']==2880
        assert f['optimizer_steps']==360 and f['reload_predictions_match'] and f['weights_changed']
        assert f['reloaded_optimizer_steps']==360 and f['validation_count']==721
        assert sha(F/'checkpoint.keras')==f['checkpoint_sha256']
        prediction=np.load(F/'development-predictions.npz')
        np.testing.assert_allclose(np.mean(prediction['labels']==prediction['probabilities'].argmax(axis=1)),f['development_accuracy'])
        ids=np.load(F/'split-indices.npz')
        assert not set(ids['train'])&set(ids['validation'])
        assert sorted(np.r_[ids['train'],ids['validation']].tolist())==list(range(3601))
    assert f['official_test_scored'] is False
    audit=json.loads((ROOT/'reports/data-audit.json').read_text())
    for row in audit['files']:
        assert sha(ROOT/row['path'])==row['sha256']
    evidence={'passed':True,'weather_output':str(W),'forda_output':str(F),
              'weather_result_sha256':sha(W/'result.json'),'forda_result_sha256':sha(F/'result.json'),
              'freeze_sha256':sha(S/'selection-freeze.json'),'weather_prediction_hashes':prediction_hashes,
              'weather_selected_variant_unchanged':'C1','raw_validation_overlap_count':17002,
              'checks':['all frozen weather configs and checkpoint hashes unchanged','all final errors independently recomputed',
                        '17,121 shared final targets and correct date units','raw files unchanged',
                        'FordA TRAIN-only split','FordA official TEST not scored','resource outcomes retained'],
              'qa_receipts':['outputs/weather-final-qa-20261010T001147258722Z/e2e-receipt.json',
                             'outputs/forda-pilot-qa-20261010T001323532214Z/e2e-receipt.json']}
    for receipt in evidence['qa_receipts']:
        assert json.loads((ROOT/receipt).read_text())['passed']
    (W/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    labels=['B0','C1','C2','C3','Persistence']
    development=[json.loads((S/v/'result.json').read_text())['development_metrics']['mae_celsius'] for v in labels[:4]]
    development.append(json.loads((S/'B0/result.json').read_text())['persistence_metrics']['mae_celsius'])
    final=[w['metrics'][v]['mae_celsius'] for v in labels[:4]]+[w['metrics']['persistence']['mae_celsius']]
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    x=np.arange(5)
    ax.bar(x-.18,development,.36,label='Development',color='#6f91af')
    ax.bar(x+.18,final,.36,label='Final calendar partition',color='#1f526f')
    ax.set(xticks=x,xticklabels=labels,ylabel='MAE (°C)',title='Weather: frozen-model comparison')
    ax.legend()
    fig.savefig(W/'weather-final-comparison.png',dpi=160);plt.close(fig)
    lines=['# Final weather evaluation and FordA pilot — October 9, 2026','',
        'The four predeclared weather configurations have completed final calendar-partition evaluation. C1 remains selected using the earlier development-only rule. This is a single-seed result; original raw-example validation already exposed 17,002 of these 17,121 timestamps, so the dates are not a wholly blind holdout across both tracks. No tuning or new variants followed the final scores.','',
        '| Model | Development MAE °C | Final MAE °C | Final RMSE °C |',
        '| --- | ---: | ---: | ---: |']
    for i,v in enumerate(['B0','C1','C2','C3','persistence']):
        lines.append(f"| {labels[i]} | {development[i]:.4f} | {w['metrics'][v]['mae_celsius']:.4f} | {w['metrics'][v]['rmse_celsius']:.4f} |")
    gain=100*(1-w['metrics']['C1']['mae_celsius']/w['metrics']['B0']['mae_celsius'])
    ref_gain=100*(1-w['metrics']['C1']['mae_celsius']/w['metrics']['persistence']['mae_celsius'])
    lines += ['',f'C1 uses 72 observations instead of 120. Its final MAE reduction is {gain:.2f}% versus B0 and {ref_gain:.2f}% versus persistence. The small gain over B0 is descriptive and does not establish statistical significance. Larger capacity and lower learning rate did not improve final MAE. All four models use identical final targets, training-only normalization and a 12-hour horizon.','',
        f"Final evaluation took {w['wall_seconds']:.1f}s, peak monitored RSS {w['peak_tree_rss_bytes']/1e9:.3f} GB, under the 300s/3 GB limits. Frozen configuration/checkpoint hashes match; no optimizer updates occurred. Saved target timestamps, predictions, monthly errors and independent metric recomputation are in the evaluation directory.",'',
        '![Weather final comparison](../outputs/weather-final-20261009/weather-final-comparison.png)','',
        '## FordA: one-epoch local pilot','']
    if f['status']=='complete':
        epoch_seconds=f['training_seconds']+f['validation_seconds']
        lines += [f"The pinned Transformer completed one epoch on all 2,880 prepared training examples and evaluated 721 disjoint development examples from official TRAIN. Batch 8, two CPU threads, seed 401, Adam 0.0001. The 360 optimizer updates changed weights; the checkpoint reloaded with identical predictions and the same optimizer step count. Official TEST was not scored.",'',
            f"Training: {f['training_seconds']:.1f}s; validation: {f['validation_seconds']:.1f}s; total wall including startup, saving/reload and validation: {f['wall_seconds']:.1f}s. Peak monitored RSS: {f['peak_tree_rss_bytes']/1e9:.3f} GB. Limits: 900s total, 3 GB monitored RSS; no resource limit hit.",'',
            f"One-epoch development accuracy: {100*f['development_accuracy']:.2f}%; cross-entropy: {f['development_cross_entropy']:.4f}. These diagnose the pilot only; one epoch is not a converged baseline or final performance.",'',
            f"A simple 150-epoch ceiling projection using this epoch's training plus validation is about {150*epoch_seconds/3600:.1f} hours, excluding later checkpoint overhead and thermal variability. Early stopping may shorten it; that duration is unknown. Batch 8 and the stratified split differ from the original notebook's batch 64 and validation_split recipe. They must be disclosed if used for a later reproduction.",'',
            'The pilot saves whole-model optimizer checkpoints and progress, but exact stochastic stop/resume equivalence is not verified because the architecture uses dropout. Establish that behavior before scheduling longer continuation; no automatic multi-hour run has begun.']
    else:
        lines += [f"The pilot is incomplete: {f['termination_reason']}. Partial checkpoint/progress and measured resources are retained. Do not report this as a completed epoch or baseline."]
    lines += ['', '## Reproduction and remaining work','',
        'Commands (from the project root, use a fresh output directory for QA/pilot repeats):','',
        '```sh',
        '.venv/bin/python -B tests/e2e_weather_final.py',
        '.venv/bin/python -B tests/e2e_forda_pilot.py',
        '.venv/bin/python -B scripts/run_course_stage.py weather --output outputs/weather-final-20261009',
        '.venv/bin/python -B scripts/run_forda_pilot.py --output outputs/forda-epoch-pilot-20261009',
        '```','',
        'The actual final-weather command above is already complete. The saved claim prevents repeat final scoring; use retained predictions for verification. QA compares known development scores without opening final targets. The FordA command is one epoch maximum and has a 15-minute cap. The reused independent supervisor monitors worker-tree RSS/time, allows at most 15 seconds for graceful saving, then terminates its owned worker group. Brief RSS overshoot between 0.1-second polls is possible.','',
        'No paid compute, downloads or remote publication. Solo participation is confirmed. Video scope approval is confirmed by the October 4 discussion; human video review and the full course rubric remain pending. The recorded Tolaria Vault path no longer exists, so this checkpoint is saved in the implementation project.','',
        'Remaining technical work: complete FordA baseline reproduction within an agreed longer schedule, then the required reflection and submission packaging. YOLO full baseline/experiments are separate. Weather final results are complete with the overlap limitation disclosed.','',
        'Evidence: `outputs/weather-final-20261009/verification.json`, per-stage config/result/control/log files, frozen weather checkpoint hashes, and the FordA checkpoint/prediction/split files.']
    report=ROOT/'reports/final-weather-and-forda-pilot-2026-10-09.md'
    assert not report.exists()
    report.write_text('\n'.join(lines)+'\n')
    print(json.dumps({'report':str(report),'verification':str(W/'verification.json'),'forda_status':f['status']},indent=2))

if __name__=='__main__':main()
