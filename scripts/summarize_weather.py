"""Verify retained development evidence and write tables/plots; never score test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--refresh', action='store_true', help='Refresh an existing report after preserving its prior version')
    args = parser.parse_args()
    suite = args.suite.resolve()
    record = json.loads((suite/'suite.json').read_text())
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    evidence = {'suite': str(suite), 'official_test_scored': False, 'runs': [], 'checks': []}
    completed = {}
    for row in record['runs']:
        folder = Path(row['output'])
        result = json.loads((folder/'result.json').read_text())
        assert result['official_test_scored'] is False
        assert not result.get('qa', False)
        item = {'variant': row['variant'], 'status': result['status'],
                'result_sha256': sha(folder/'result.json'),
                'config_sha256': sha(folder/'config.json'),
                'wall_seconds': result['wall_seconds'], 'peak_tree_rss_bytes': result['peak_tree_rss_bytes']}
        if result['status'] == 'complete':
            assert result['weights_changed'] and result['finite_results'] and result['reload_predictions_match']
            state = json.loads((folder/'state.json').read_text())
            assert state['complete'] and state['optimizer_steps'] == result['optimizer_steps']
            assert result['optimizer_steps'] == result['completed_epochs'] * int(np.ceil(result['train_examples']/256))
            assert result['selected_epoch'] == min(result['history'], key=lambda h: h['development_mse'])['epoch']
            checkpoint = folder/result['selected_checkpoint']
            assert sha(checkpoint) == result['selected_checkpoint_sha256']
            source = suite/'code-snapshot' if (suite/'code-snapshot').exists() else ROOT/'scripts'
            assert result['configuration']['worker_sha256'] == sha(source/'weather_worker.py')
            assert result['configuration']['runner_sha256'] == sha(source/'run_weather.py')
            prediction_path = folder/'development-predictions.npz'
            if (folder/'timestamp-correction.json').exists():
                correction = json.loads((folder/'timestamp-correction.json').read_text())
                assert sha(prediction_path) == correction['original_predictions_sha256']
                prediction_path = folder/correction['corrected_predictions_file']
                assert sha(prediction_path) == correction['corrected_predictions_sha256']
                item['timestamp_correction_sha256'] = sha(folder/'timestamp-correction.json')
            predictions = np.load(prediction_path)
            assert len(predictions['target_time_ns']) == result['development_examples']
            for array in predictions.values():
                assert np.isfinite(array).all()
            for name, array in [('development_metrics', 'prediction_celsius'), ('persistence_metrics', 'persistence_celsius')]:
                errors = predictions[array].astype('float64')-predictions['target_celsius'].astype('float64')
                np.testing.assert_allclose(np.mean(np.abs(errors)), result[name]['mae_celsius'], rtol=0, atol=1e-5)
                np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), result[name]['rmse_celsius'], rtol=0, atol=1e-5)
            item.update(checkpoint_sha256=sha(checkpoint), predictions_sha256=sha(prediction_path),
                        development_metrics=result['development_metrics'], persistence_metrics=result['persistence_metrics'])
            completed[row['variant']] = (result, predictions)
        evidence['runs'].append(item)
    clean = [v for v in ['B0','C1','C2','C3'] if v in completed]
    if len(clean) == 4:
        for variant in clean:
            result, predictions = completed[variant]
            assert result['train_examples'] == 43645 and result['development_examples'] == 8396
            assert result['target_ids_sha256'] == completed['B0'][0]['target_ids_sha256']
            np.testing.assert_array_equal(predictions['target_time_ns'], completed['B0'][1]['target_time_ns'])
            np.testing.assert_array_equal(predictions['target_celsius'], completed['B0'][1]['target_celsius'])
        evidence['development_selected_variant'] = min(clean, key=lambda v: completed[v][0]['development_metrics']['mae_celsius'])
        freeze = json.loads((suite/'selection-freeze.json').read_text())
        assert freeze['selected_variant'] == evidence['development_selected_variant']
        for row in freeze['runs']:
            assert row['selected_checkpoint_sha256'] == completed[row['variant']][0]['selected_checkpoint_sha256']
        evidence['selection_freeze_sha256'] = sha(suite/'selection-freeze.json')
    if 'raw' in completed:
        protocol = Path(completed['raw'][0]['configuration']['protocol'])
        data = np.load(protocol/'protocol-data.npz')
        cleaned_test_targets = data['time_ns'][data['weather_test']+12]
        raw_development_targets = completed['raw'][1]['target_time_ns']
        overlap = len(set(cleaned_test_targets.tolist()) & set(raw_development_targets.tolist()))
        evidence['raw_validation_overlap_with_cleaned_test_targets'] = overlap
        evidence['cleaned_test_blind_to_all_tracks'] = overlap == 0
    audit = json.loads((ROOT/'reports/data-audit.json').read_text())
    for row in audit['files']:
        assert sha(ROOT/row['path']) == row['sha256']
    evidence['checks'] = ['raw input hashes unchanged', 'no controlled-model final-test scoring',
        'complete-run optimizer counts and finite results', 'selected checkpoint hashes',
        'saved/reloaded predictions match', 'original-unit metrics independently recomputed',
        'identical cleaned development targets and normalization', 'source/configuration provenance']

    figure, axes = plt.subplots(2,2, figsize=(10,7), layout='constrained')
    for axis, variant in zip(axes.flat, ['B0','C1','C2','C3']):
        if variant not in completed:
            axis.set_title(variant+' incomplete'); continue
        r = completed[variant][0]
        epochs = [h['epoch'] for h in r['history']]
        axis.plot(epochs,[h['training_mse'] for h in r['history']],label='Training')
        axis.plot(epochs,[h['development_mse'] for h in r['history']],label='Development')
        axis.axvline(r['selected_epoch'],color='gray',linestyle=':',label='Selected epoch')
        axis.set(title=variant, xlabel='Epoch', ylabel='Normalized MSE')
        axis.legend(fontsize=8)
    figure.savefig(suite/'cleaned-learning-curves.png', dpi=160)
    plt.close(figure)
    if 'raw' in completed:
        r = completed['raw'][0]
        figure, axis = plt.subplots(figsize=(7,4), layout='constrained')
        axis.plot([h['epoch'] for h in r['history']],[h['training_mse'] for h in r['history']],label='Training')
        axis.plot([h['epoch'] for h in r['history']],[h['development_mse'] for h in r['history']],label='Development')
        axis.set(title='Original raw-example reproduction (separate track)', xlabel='Epoch', ylabel='Normalized MSE')
        axis.legend()
        figure.savefig(suite/'raw-learning-curves.png', dpi=160); plt.close(figure)

    if clean:
        reference = completed[clean[0]][0]['persistence_metrics']['mae_celsius']
        figure, axis = plt.subplots(figsize=(7,4), layout='constrained')
        values = [completed[v][0]['development_metrics']['mae_celsius'] for v in clean] + [reference]
        axis.bar(clean+['Persistence'], values, color=['#3467a1']*len(clean)+['#858585'])
        axis.set(title='Cleaned weather: development error', ylabel='MAE (°C)')
        for i, value in enumerate(values):
            axis.text(i, value+.025, f'{value:.3f}', ha='center', fontsize=9)
        figure.savefig(suite/'development-comparison.png', dpi=160); plt.close(figure)

    with (suite/'development-monthly-errors.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['variant','month','count','mae_celsius','rmse_celsius','persistence_mae_celsius'])
        for variant in clean:
            _, predictions = completed[variant]
            months = predictions['target_time_ns'].astype('datetime64[ns]').astype('datetime64[M]')
            for month in np.unique(months):
                mask = months == month
                errors = predictions['prediction_celsius'][mask].astype('float64')-predictions['target_celsius'][mask]
                persistence = predictions['persistence_celsius'][mask].astype('float64')-predictions['target_celsius'][mask]
                writer.writerow([variant,str(month),int(mask.sum()),float(np.mean(np.abs(errors))),float(np.sqrt(np.mean(errors**2))),float(np.mean(np.abs(persistence)))])

    report = ['# Bounded weather experiments — October 2, 2026', '',
        'Local CPU only; no cloud services or paid compute. All scores below use each track\'s development data. The four cleaned variants have no final-test predictions; the original reproduction validates on a later partition overlapping cleaned final-test dates, as documented below.', '',
        '## Cleaned controlled benchmark', '',
        '43,645 training and 8,396 development targets. Shared eligible targets; training-only normalization; exact 12-hour forecast. Seed 401, batch 256, chronological training order, Adam, up to ten epochs, development-MSE patience 3. Restore the lowest-development-MSE checkpoint within each run, then compare variants by development MAE.', '',
        '| Run | Context | Units | Learning rate | Epochs / selected | MAE °C | RMSE °C | Wall s | Peak RSS GB |',
        '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    for variant in clean:
        r = completed[variant][0]; c=r['configuration']; m=r['development_metrics']
        report.append(f"| {variant} | {c['context']} | {c['units']} | {c['learning_rate']} | {r['completed_epochs']} / {r['selected_epoch']} | {m['mae_celsius']:.4f} | {m['rmse_celsius']:.4f} | {r['wall_seconds']:.1f} | {r['peak_tree_rss_bytes']/1e9:.3f} |")
    if clean:
        reference = completed[clean[0]][0]['persistence_metrics']
        report += ['', f"Persistence (last observed temperature): MAE **{reference['mae_celsius']:.4f}°C**, RMSE **{reference['rmse_celsius']:.4f}°C**."]
    if len(clean)==4:
        baseline = completed['B0'][0]['development_metrics']['mae_celsius']
        report += ['', 'Changes relative to B0 (lower MAE is better):']
        for variant, label in [('C1','shorter context'),('C2','more LSTM units'),('C3','lower learning rate')]:
            error = completed[variant][0]['development_metrics']['mae_celsius']
            report.append(f"- {variant}, {label}: {100*(baseline-error)/baseline:+.2f}% relative MAE reduction ({error-baseline:+.4f}°C change).")
        report += ['', f"Development-selected variant: **{evidence['development_selected_variant']}**. This is a one-seed development comparison, not final-test performance or statistical significance. Retain all configurations and negative outcomes."]
    report += ['', '![Cleaned learning curves](../'+str(suite.relative_to(ROOT))+'/cleaned-learning-curves.png)', '',
               '![Development comparison](../'+str(suite.relative_to(ROOT))+'/development-comparison.png)', '',
               '## Original supplied weather reproduction — separate track', '']
    if 'raw' in completed:
        r=completed['raw'][0]; m=r['development_metrics']; p=r['persistence_metrics']
        report += [f"Completed {r['completed_epochs']} epochs, selected epoch {r['selected_epoch']}; {r['train_examples']:,} training and {r['development_examples']:,} development windows. MAE {m['mae_celsius']:.4f}°C; RMSE {m['rmse_celsius']:.4f}°C. Raw-track persistence MAE {p['mae_celsius']:.4f}°C. Wall {r['wall_seconds']:.1f}s; peak monitored RSS {r['peak_tree_rss_bytes']/1e9:.3f} GB.", '',
        'The pinned source architecture, seven selected features, raw normalization boundary, 120 observations sampled every six rows, target offset 792, batch 256, learning rate 0.001, ten-epoch ceiling and patience 5 are preserved. The final observed offset is 714, so the original target separation is nominally 13 hours. Raw duplicates, irregular timestamps and sentinel values remain unchanged. A chronological batched training loop replaces tf.data/model.fit for resource control and checkpointing; this is a disclosed local reproduction adaptation, not an untouched notebook execution. Both final-epoch and best-development checkpoints are retained; reported metrics use the best checkpoint. Do not compare raw and cleaned scores as architecture improvements.', '',
        '![Raw reproduction learning curves](../'+str(suite.relative_to(ROOT))+'/raw-learning-curves.png)', '',
        f"Evaluation overlap: original raw validation includes **{evidence['raw_validation_overlap_with_cleaned_test_targets']:,}** timestamps also in the cleaned benchmark's final-test target set. The raw reproduction is prescribed separately and ran after the four controlled configurations were fixed and trained. Its results must not influence further cleaned-model tuning. The cleaned variants have not been evaluated on those final targets, but those years are not a completely blind holdout across all tracks. No claim of wholly untouched data is warranted."]
    else:
        report += ['Original reproduction did not complete in this batch; retain partial artifacts and the recorded stop reason.']
    report += ['', '## Controls, verification and remaining work', '',
       f"Suite wall time: {record['wall_seconds']:.1f}s. Limits: ten minutes/run, twenty minutes for this batch, 3 GB process-tree RSS, two TensorFlow CPU threads, one model at a time. An independent supervisor polls RSS/time every 0.1s and permits at most 15s for graceful checkpointing before killing the owned process group. Polling is a monitored threshold, so brief RSS overshoot is possible. No paid services or downloads were used; no cleaned-model final-test predictions were made.", '',
       'The E2E receipt verifies actual updates, exact stop/resume equivalence, optimizer/epoch continuity, selected checkpoints, serialization, time/memory termination, refusal to overwrite outputs, and rejection of changed data/configuration. Post-run checks independently recompute original-unit errors, verify identical controlled targets and checkpoint/source hashes, and confirm every raw input hash remains unchanged. Saved per-epoch curves, development predictions, persistence, monthly errors, settings, logs and model checkpoints permit repeatable inspection.', '',
       'Post-run verification found a raw timestamp export unit bug (microseconds labeled as nanoseconds). Training, model selection and numerical scores are unchanged. Original prediction bytes and execution code are preserved. A separately checksummed `raw/development-predictions-time-corrected.npz` is reconstructed from source dates; `raw/timestamp-correction.json` binds both exports and verifies every non-timestamp array is identical. Future worker exports use explicit nanoseconds, verified by a failing-then-passing raw-training E2E regression. Completed experiment source hashes resolve to `code-snapshot/`; the current worker differs only in this timestamp conversion.', '',
       'Limits: a single seed, overlapping windows, development-based selection, original raw data anomalies, and raw-validation/cleaned-test date overlap. Evaluate only the already fixed cleaned configurations on final targets; do not tune them using raw later-period results or those final scores. FordA Transformer reproduction and the complete instructor rubric/reflection/submission remain outstanding.', '',
       f"Evidence: `{suite.relative_to(ROOT)}/suite.json`, `verification.json`, per-run `config.json`, `state.json`, `result.json`, `control.json`, logs and checkpoints. Reproduction commands are recorded verbatim in `suite.json`. Resume with the same original command plus `--resume` only while its cumulative budget remains available."]
    (suite/'verification.json').write_text(json.dumps(evidence, indent=2)+'\n')
    path = ROOT/'reports'/('weather-experiments-'+suite.name.removeprefix('weather-experiments-')+'.md')
    assert not path.exists() or args.refresh, 'Preserve existing report unless explicitly refreshed'
    if path.exists():
        prior = suite/('report-before-refresh-'+sha(path)[:12]+'.md')
        if not prior.exists():
            prior.write_bytes(path.read_bytes())
    path.write_text('\n'.join(report)+'\n')
    with (ROOT/'reports/experiments.csv').open(newline='') as stream:
        existing = {r[0] for r in csv.reader(stream) if r}
    with (ROOT/'reports/experiments.csv').open('a', newline='') as stream:
        writer=csv.writer(stream)
        for variant,(r,_) in completed.items():
            if suite.name+'-'+variant in existing:
                continue
            writer.writerow([suite.name+'-'+variant,'completed development only','forecasting',variant,401,
                             'development_mae_celsius',r['development_metrics']['mae_celsius'],r['wall_seconds'],str((suite/variant).relative_to(ROOT))])
    print(json.dumps({'report':str(path),'verification':str(suite/'verification.json'),'development_selected_variant':evidence.get('development_selected_variant')},indent=2))


if __name__ == '__main__':
    main()
