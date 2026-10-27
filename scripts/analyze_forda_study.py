"""Independently verify completed/partial FordA development study caches; no model calls."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
import psutil
import numpy as np
from run_weather import atomic_json, sha
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'outputs/protocol-20260926T181423583378Z'


def analyze(study, output, qa):
    plan = json.loads((study / 'plan.json').read_text())
    queue = json.loads((study / 'queue-state.json').read_text())
    assert qa == plan['qa'], 'QA identity mismatch'
    assert queue['status'] in {'complete', 'paused', 'budget_exhausted', 'failed'}, 'Study is still running'
    if 'pid' in queue:
        try:
            owner = psutil.Process(queue['pid'])
            assert (abs(owner.create_time() - queue['process_create_time']) > .01
                    or owner.status() == psutil.STATUS_ZOMBIE), 'Queue is still alive'
        except psutil.NoSuchProcess:
            pass
    if qa:
        truth = np.load(study / 'qa-truth.npz')
        ids, labels, training_labels = truth['ids'], truth['labels'], truth['training_labels']
    else:
        protocol = np.load(PROTOCOL / 'protocol-data.npz')
        assert sha(PROTOCOL / 'protocol-data.npz') == plan['bindings']['protocol_sha256']
        assert sha(ROOT / 'data/forda/FordA_TRAIN.tsv') == plan['bindings']['raw_train_sha256']
        raw_labels = (np.loadtxt(ROOT / 'data/forda/FordA_TRAIN.tsv', delimiter='\t', usecols=0) == 1).astype('int32')
        ids = protocol['forda_validation']
        labels = raw_labels[ids]
        training_labels = raw_labels[protocol['forda_train']]
        assert len(ids) == 721 and len(training_labels) == 2880
        assert not set(ids) & set(protocol['forda_train'])
    majority = int(np.bincount(training_labels, minlength=2).argmax())
    arms, histories, evidence = [], {}, {}
    for arm in plan['arms']:
        folder = study / arm
        if not (folder / 'state.json').exists():
            arms.append({'arm': arm, 'status': 'not_started', 'completed_epochs': 0})
            continue
        state = json.loads((folder / 'state.json').read_text())
        result = json.loads((folder / 'result.json').read_text()) if (folder / 'result.json').exists() else {'status': 'incomplete'}
        history = state['history']
        histories[arm] = history
        assert [r['epoch'] for r in history] == list(range(1, state['epoch'] + 1))
        for row in history:
            assert np.isfinite(list(row.values())).all()
        complete = result['status'] == 'complete'
        row = {'arm': arm, 'status': 'complete' if complete else 'partial', 'completed_epochs': state['epoch'],
               'partial_epoch_examples': state['offset'], 'history': history}
        if not complete:
            row['reason'] = result.get('termination_reason') or result.get('reason', 'incomplete evidence')
            arms.append(row)
            continue  # Never use a stale final-prediction export for a partial arm.
        assert state['status'] == 'complete' and history
        config = json.loads((folder / 'config.json').read_text())
        freeze = json.loads((folder / 'selection-freeze.json').read_text())
        assert config['qa'] == result['qa'] == qa and not result['official_test_scored']
        assert config['arm'] == result['arm'] == arm and config['plan_sha256'] == sha(study / 'plan.json')
        assert freeze['status'] == 'complete' and freeze['config_sha256'] == sha(folder / 'config.json')
        best = min(history, key=lambda r: r['development_cross_entropy'])
        assert best['epoch'] == state['best_epoch'] == result['best_epoch'] == freeze['best_epoch']
        snapshot = state['best_snapshot']
        assert snapshot == freeze['snapshot']
        for kind in ('checkpoint', 'variables'):
            assert sha(folder / snapshot[kind + '_file']) == snapshot[kind + '_sha256'], 'Selected checkpoint changed'
        prediction = np.load(folder / 'development-predictions.npz')
        np.testing.assert_array_equal(prediction['original_train_row'], ids)
        np.testing.assert_array_equal(prediction['labels'], labels)
        probability = prediction['probabilities']
        assert probability.shape == (len(ids), 2) and np.isfinite(probability).all()
        assert (probability >= 0).all() and (probability <= 1).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-6)
        predicted = probability.argmax(axis=1)
        cross_entropy = float(np.mean(-np.log(np.clip(probability[np.arange(len(ids)), labels], 1e-7, 1))))
        accuracy = float(np.mean(predicted == labels))
        confusion = np.zeros((2, 2), dtype=int)
        np.add.at(confusion, (labels, predicted), 1)
        balanced = float(np.mean(np.diag(confusion) / confusion.sum(axis=1)))
        np.testing.assert_allclose([cross_entropy] * 4, [best['development_cross_entropy'], state['best_loss'], result['development_cross_entropy'], freeze['best_development_cross_entropy']], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(accuracy, result['development_accuracy'], atol=1e-9)
        assert result['history'] == history and result['completed_epochs'] == state['epoch']
        row.update(best_epoch=best['epoch'], cross_entropy=cross_entropy, accuracy=accuracy,
                   balanced_accuracy=balanced, confusion_matrix=confusion.tolist(),
                   parameters=result['parameters'], wall_seconds=result['wall_seconds'],
                   peak_tree_rss_bytes=result['peak_tree_rss_bytes'], early_stopped=result['early_stopped'],
                   checkpoint_sha256=snapshot['checkpoint_sha256'],
                   checkpoint=str(folder / snapshot['checkpoint_file']))
        for filename in ('config.json', 'state.json', 'result.json', 'selection-freeze.json', 'development-predictions.npz'):
            evidence[str(folder / filename)] = sha(folder / filename)
        arms.append(row)
    if queue['status'] == 'complete':
        assert all(a['status'] == 'complete' for a in arms), 'Queue completion requires every arm'
    complete_arms = [a for a in arms if a['status'] == 'complete']
    verification = {'passed': True, 'qa': qa, 'scope': 'TRAIN-derived development only; no official TEST or model calls',
                    'queue_status': queue['status'], 'aggregate_wall_seconds': queue['accounted_wall_seconds'],
                    'plan_sha256': sha(study / 'plan.json'), 'analyzer_sha256': sha(__file__),
                    'development_count': len(ids), 'training_majority_class': majority,
                    'majority_accuracy': float(np.mean(labels == majority)), 'arms': arms,
                    'development_candidate': min(complete_arms, key=lambda a: a['cross_entropy'])['arm'] if complete_arms else None,
                    'candidate_is_final_test_freeze': False, 'evidence_sha256': evidence}
    # All verification precedes output creation; failed verification cannot look complete.
    output.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = {'M': '#8962ad', 'P': '#c77b23', 'A': '#277a9c', 'AP': '#23825c'}
    for arm, history in histories.items():
        epochs = [r['epoch'] for r in history]
        color = colors[arm]
        axes[0].plot(epochs, [r['training_cross_entropy'] for r in history], '--', color=color, alpha=.65)
        axes[0].plot(epochs, [r['development_cross_entropy'] for r in history], color=color, label=arm)
        axes[1].plot(epochs, [100 * r['development_accuracy'] for r in history], color=color, label=arm)
    axes[0].set(title='Cross entropy (solid dev; dashed train)', ylabel='Cross entropy')
    axes[1].axhline(verification['majority_accuracy'] * 100, color='#777777', ls=':', label='TRAIN majority')
    axes[1].set(title='Development accuracy', ylabel='Accuracy (%)')
    for ax in axes:
        ax.set_xlabel('Completed epoch')
        ax.grid(alpha=.18)
        ax.legend(frameon=False)
    fig.suptitle('FordA M/P/A/AP — single seed, development data' + (' — QA fixture' if qa else ''))
    for suffix in ('png', 'svg'):
        fig.savefig(output / ('learning-curves.' + suffix), dpi=170)
    plt.close(fig)
    lines = ['# FordA development study' + (' — QA fixture' if qa else ''), '',
             f"Queue: **{queue['status']}**. Official TEST was not read. Single seed {plan['seed']}; max {plan['epochs']} epochs, development-selected checkpoints.", '',
             '| Arm | Status | Epochs / best | Accuracy | Balanced accuracy | CE | Runtime s |',
             '|---|---|---:|---:|---:|---:|---:|']
    for a in arms:
        if a['status'] == 'complete':
            lines.append(f"| {a['arm']} | complete | {a['completed_epochs']} / {a['best_epoch']} | {a['accuracy']:.4%} | {a['balanced_accuracy']:.4%} | {a['cross_entropy']:.6f} | {a['wall_seconds']:.1f} |")
        else:
            lines.append(f"| {a['arm']} | {a['status']} | {a['completed_epochs']} / — | — | — | — | — |")
    lines += ['', '![Learning histories](learning-curves.png)', '',
              'Dashed training losses are accumulated during changing weights and dropout; solid development losses use inference mode at epoch end. Their gap alone does not establish overfitting or underfitting. Compare common completed epochs as well as selected endpoints. Partial arms exclude any stale prediction export.', '',
              'AP−A tests positions conditional on attention; AP−P compares attention to the specified pointwise replacement. M is not capacity matched. One seed and one development split cannot establish general superiority or across-seed uncertainty. The reported candidate is an analysis result, not authorization for final scoring or retuning.', '',
              '[Independent verification and complete histories](verification.json) bind source, predictions, checkpoint identities and recomputed metrics. Frozen model comparison and official TEST require a separate protocol.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    verification['figure_sha256'] = {name: sha(output / name) for name in ('learning-curves.png', 'learning-curves.svg')}
    atomic_json(output / 'verification.json', verification)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qa', action='store_true')
    args = parser.parse_args()
    assert not args.output.exists(), 'Preserve existing analysis evidence'
    analyze(args.study.resolve(), args.output.resolve(), args.qa)
    print(args.output / 'verification.json')


if __name__ == '__main__':
    main()
