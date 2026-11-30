"""Train the FordA patch Transformer arms on the development split; docs/forda-round2-protocol.md.

run: one arm and seed under the shared supervisor (900 s, 3 GB, 2 threads).
suite: PT and PM with seeds 401-403 one at a time, then the summary. FordA TEST is never opened.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'outputs/protocol-20260926T181423583378Z'
SEEDS = [401, 402, 403]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(out):
    opened = (out/'opened-files.txt').open('a')

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, os.PathLike)):
            path = os.fspath(args[0])
            if 'FordA_TEST' in path:
                raise PermissionError('FordA TEST is closed')
            if 'FordA' in path:
                opened.write(path + '\n')
                opened.flush()
    sys.addaudithook(audit)
    os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2',
                      OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TF_NUM_INTRAOP_THREADS='2',
                      TF_NUM_INTEROP_THREADS='2', TF_ENABLE_ONEDNN_OPTS='0', TF_DETERMINISTIC_OPS='1')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    import numpy as np
    sys.path.insert(0, str(ROOT/'scripts'))
    from forda_patch_model import build
    config = json.loads((out/'config.json').read_text())
    with np.load(PROTOCOL/'protocol-data.npz') as d:
        train_ids, val_ids = d['forda_train'], d['forda_validation']
    if config['qa']:
        train_ids, val_ids = train_ids[:64], val_ids[:16]
    assert not set(train_ids.tolist()) & set(val_ids.tolist())
    raw = np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv', delimiter='\t')
    x, y = raw[:, 1:, None].astype('float32'), (raw[:, 0] == 1).astype('int32')
    assert x.shape == (3601, 500, 1) and np.isfinite(x).all()
    model = build(config['arm'], config['seed'])
    model.compile(optimizer=keras.optimizers.Adam(config['learning_rate']), loss='sparse_categorical_crossentropy')
    history, best = [], {'loss': np.inf, 'epoch': None, 'weights': None}
    rng = np.random.default_rng(config['seed'])
    wait = 0
    for epoch in range(1, config['epochs']+1):
        order = rng.permutation(train_ids)
        losses = []
        for start in range(0, len(order), config['batch_size']):
            ids = order[start:start+config['batch_size']]
            losses.append(float(model.train_on_batch(x[ids], y[ids])) * len(ids))
        probability = model.predict(x[val_ids], batch_size=256, verbose=0)
        loss = float(np.mean(-np.log(np.clip(probability[np.arange(len(val_ids)), y[val_ids]], 1e-7, 1))))
        row = {'epoch': epoch, 'training_cross_entropy': sum(losses)/len(order),
               'development_cross_entropy': loss,
               'development_accuracy': float(np.mean(probability.argmax(1) == y[val_ids]))}
        assert np.isfinite(row['training_cross_entropy']) and np.isfinite(loss)
        history.append(row)
        print(json.dumps(row), flush=True)
        if loss < best['loss']:
            best, wait = {'loss': loss, 'epoch': epoch, 'weights': model.get_weights()}, 0
        else:
            wait += 1
            if wait >= config['patience']:
                break
    model.set_weights(best['weights'])
    model.save(out/'selected.keras')
    probability = model.predict(x[val_ids], batch_size=256, verbose=0)
    np.savez_compressed(out/'development-predictions.npz', original_train_row=val_ids, labels=y[val_ids],
                        probabilities=probability)
    result = {'status': 'complete', 'qa': config['qa'], 'arm': config['arm'], 'seed': config['seed'],
              'official_test_scored': False, 'completed_epochs': len(history), 'selected_epoch': best['epoch'],
              'early_stopped': wait >= config['patience'],
              'development_cross_entropy': float(np.mean(-np.log(np.clip(
                  probability[np.arange(len(val_ids)), y[val_ids]], 1e-7, 1)))),
              'development_accuracy': float(np.mean(probability.argmax(1) == y[val_ids])),
              'development_count': len(val_ids), 'parameters': model.count_params(),
              'selected_sha256': sha(out/'selected.keras'), 'history': history}
    (out/'result.json').write_text(json.dumps(result, indent=2) + '\n')


def run(arm, seed, out, qa):
    from run_weather import supervise
    out = out.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out.exists():
        raise SystemExit('Use a fresh output inside the project outputs')
    out.mkdir(parents=True)
    config = {'arm': arm, 'seed': seed, 'qa': qa, 'learning_rate': .001, 'batch_size': 32,
              'epochs': 2 if qa else 100, 'patience': 15,
              'builder_sha256': sha(ROOT/'scripts/forda_patch_model.py'), 'runner_sha256': sha(__file__),
              'protocol_sha256': sha(ROOT/'docs/forda-round2-protocol.md')}
    (out/'config.json').write_text(json.dumps(config, indent=2) + '\n')
    control = supervise([sys.executable, '-B', __file__, 'worker', '--output', str(out)], out,
                        300 if qa else 900, 3000)
    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'worker', 'suite'])
    parser.add_argument('--arm', choices=['PT', 'PM'])
    parser.add_argument('--seed', type=int, choices=SEEDS, default=401)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qa', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT/'scripts'))
    if args.stage == 'worker':
        worker(args.output.resolve())
    elif args.stage == 'run':
        control = run(args.arm, args.seed, args.output, args.qa)
        print(json.dumps(control))
        if control['status'] != 'complete':
            raise SystemExit(1)
    else:
        import numpy as np
        suite = args.output.resolve()
        suite.mkdir(parents=True, exist_ok=True)
        for arm in ['PT', 'PM']:
            for seed in SEEDS:
                if not (suite/f'{arm}-{seed}').exists():
                    control = run(arm, seed, suite/f'{arm}-{seed}', False)
                    result = json.loads((suite/f'{arm}-{seed}'/'result.json').read_text())
                    print(json.dumps({'run': f'{arm}-{seed}', 'status': control['status'],
                                      'accuracy': result.get('development_accuracy'),
                                      'epochs': result.get('completed_epochs'),
                                      'selected': result.get('selected_epoch'),
                                      'seconds': round(control['wall_seconds'], 1)}), flush=True)
        results = {f'{arm}-{seed}': json.loads((suite/f'{arm}-{seed}'/'result.json').read_text())
                   for arm in ['PT', 'PM'] for seed in SEEDS}
        complete = {arm: all(results[f'{arm}-{s}']['status'] == 'complete' for s in SEEDS) for arm in ['PT', 'PM']}
        accuracy = {arm: [results[f'{arm}-{s}'].get('development_accuracy') for s in SEEDS] for arm in ['PT', 'PM']}
        summary = {'complete': complete, 'development_accuracy': accuracy,
                   'median': {arm: float(np.median(v)) for arm, v in accuracy.items() if complete[arm]}}
        if all(complete.values()):
            summary['attention_helps'] = bool(summary['median']['PT'] - summary['median']['PM'] >= .01 and
                                              sum(a > b for a, b in zip(accuracy['PT'], accuracy['PM'])) >= 2)
        (suite/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
