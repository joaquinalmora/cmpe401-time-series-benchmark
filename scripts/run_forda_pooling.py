"""Bounded FordA pooling ablation with checkpoint continuation across short sessions.

Official TEST is never read here. The old one-epoch pilot is preserved separately.
"""
import argparse
import fcntl
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid
from run_weather import atomic_json, sha, supervise
from forda_pooling_model import build

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'outputs/protocol-20260926T181423583378Z'
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


def bindings():
    audit = json.loads((ROOT/'reports/data-audit.json').read_text())
    raw = next(row for row in audit['files'] if row['path'] == 'data/forda/FordA_TRAIN.tsv')
    assert sha(ROOT/raw['path']) == raw['sha256']
    receipt = json.loads((PROTOCOL/'e2e-receipt.json').read_text())
    assert receipt['passed'] and sha(PROTOCOL/'protocol-data.npz') == receipt['derivative_sha256']
    source = next(row for row in json.loads((ROOT/'notebooks/sources.json').read_text())['files']
                  if row['local'] == '01_forda_transformer.ipynb')
    assert sha(ROOT/'notebooks'/source['local']) == source['prepared_sha256']
    import importlib.metadata as metadata
    return {'raw_train_sha256': raw['sha256'], 'protocol_sha256': receipt['derivative_sha256'],
        'notebook_sha256': source['prepared_sha256'], 'runner_sha256': sha(__file__),
        'supervisor_sha256': sha(ROOT/'scripts/run_weather.py'),
        'model_builder_sha256': sha(ROOT/'scripts/forda_pooling_model.py'),
        'versions': {name: metadata.version(name) for name in ('tensorflow', 'keras', 'numpy')}}


def worker(out, pause_steps, stop_at):
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2',
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TF_NUM_INTRAOP_THREADS='2',
        TF_NUM_INTEROP_THREADS='2', TF_ENABLE_ONEDNN_OPTS='0', TF_DETERMINISTIC_OPS='1',
        KERAS_HOME=str(ROOT/'data/keras-cache'))
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    from keras import layers
    import numpy as np
    keras.utils.set_random_seed(401)
    config = json.loads((out/'config.json').read_text())
    assert config['bindings'] == bindings(), 'Source/data/runtime changed'
    data = np.load(PROTOCOL/'protocol-data.npz')
    train_ids, val_ids = data['forda_train'], data['forda_validation']
    if config['qa']:
        train_ids, val_ids = train_ids[:24], val_ids[:16]
    assert not set(train_ids) & set(val_ids)
    raw = np.loadtxt(ROOT/'data/forda/FordA_TRAIN.tsv', delimiter='\t')
    x, y = raw[:, 1:, None].astype('float32'), (raw[:, 0] == 1).astype('int32')
    assert x.shape == (3601, 500, 1) and np.isfinite(x).all()
    np.savez(out/'split-indices.npz', train=train_ids, validation=val_ids)

    def variables(model):
        return {**{f'model_{i}': v.numpy() for i, v in enumerate(model.variables)},
                **{f'optimizer_{i}': v.numpy() for i, v in enumerate(model.optimizer.variables)}}

    def load(snapshot):
        assert sha(out/snapshot['checkpoint_file']) == snapshot['checkpoint_sha256']
        assert sha(out/snapshot['variables_file']) == snapshot['variables_sha256']
        loaded = keras.models.load_model(out/snapshot['checkpoint_file'])
        saved = np.load(out/snapshot['variables_file'])
        assert len(saved.files) == len(loaded.variables) + len(loaded.optimizer.variables)
        # Keras archives restore weights/Adam but do not preserve every dropout generator.
        # Restore those generators explicitly, before another stochastic training call.
        for i, variable in enumerate(loaded.variables):
            value = saved[f'model_{i}']
            if 'seed_generator' not in variable.path:
                np.testing.assert_array_equal(variable.numpy(), value)
            assert tuple(variable.shape) == value.shape
            variable.assign(value)
        for i, variable in enumerate(loaded.optimizer.variables):
            np.testing.assert_array_equal(variable.numpy(), saved[f'optimizer_{i}'])
        return loaded

    model = build(keras, ROOT/'notebooks/01_forda_transformer.ipynb')
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='sparse_categorical_crossentropy', run_eagerly=True)
    model.optimizer.build(model.trainable_variables)
    seed_layout = [{'index': i, 'path': v.path, 'shape': list(v.shape), 'dtype': str(v.dtype)}
                   for i, v in enumerate(model.variables) if 'seed_generator' in v.path]
    assert len(seed_layout) == 13, 'All attention/encoder/MLP dropout generators must be present'
    if (out/'state.json').exists():
        state = json.loads((out/'state.json').read_text())
        assert seed_layout == json.loads((out/'seed-layout.json').read_text())
        assert sha(out/state['checkpoint_file']) == state['checkpoint_sha256']
        assert sha(out/state['variables_file']) == state['variables_sha256']
        saved = np.load(out/state['variables_file'])
        assert len(saved.files) == len(model.variables) + len(model.optimizer.variables)
        for prefix, group in [('model', model.variables), ('optimizer', model.optimizer.variables)]:
            for i, variable in enumerate(group):
                value = saved[f'{prefix}_{i}']
                assert value.shape == tuple(variable.shape)
                variable.assign(value)
                np.testing.assert_array_equal(variable.numpy(), value)
        assert int(model.optimizer.iterations.numpy()) == state['optimizer_steps']
        state['resume_restoration_verified'] = True
    else:
        atomic_json(out/'seed-layout.json', seed_layout)
        state = {'epoch': 0, 'offset': 0, 'loss_sum': 0., 'optimizer_steps': 0,
            'best_loss': None, 'best_epoch': None, 'best_snapshot': None, 'wait': 0, 'history': [],
            'status': 'paused', 'resume_restoration_verified': False}

    def save(best=False):
        generation = 'checkpoint-' + uuid.uuid4().hex
        checkpoint, arrays = out/(generation+'.keras'), out/(generation+'.npz')
        model.save(checkpoint)
        np.savez_compressed(arrays, **variables(model))
        snapshot = {'checkpoint_file': checkpoint.name, 'checkpoint_sha256': sha(checkpoint),
            'variables_file': arrays.name, 'variables_sha256': sha(arrays)}
        state.update(snapshot, optimizer_steps=int(model.optimizer.iterations.numpy()))
        if best:
            state['best_snapshot'] = snapshot.copy()
        atomic_json(out/'state.json', state)
        # Only prune superseded generations created by this run after the pointer commits.
        keep = {checkpoint.name, arrays.name}
        if state['best_snapshot']:
            keep.update(state['best_snapshot'][key] for key in ('checkpoint_file', 'variables_file'))
        for old in out.glob('checkpoint-*'):
            if old.suffix in {'.keras', '.npz'} and old.name not in keep:
                old.unlink()

    def pause(reason):
        state['status'] = 'paused'
        save()
        atomic_json(out/'result.json', {'status': 'paused', 'reason': reason,
            'completed_epochs': state['epoch'], 'optimizer_steps': state['optimizer_steps'],
            'qa': config['qa'], 'official_test_scored': False})

    session_steps = 0
    while state['epoch'] < config['epochs'] and state['wait'] < config['patience']:
        epoch = state['epoch']
        order = np.random.default_rng(401 + epoch).permutation(train_ids)
        while state['offset'] < len(order):
            if STOP or time.time() >= stop_at:
                pause('signal' if STOP else 'session_window'); return
            start = state['offset']
            ids = order[start:start+config['batch_size']]
            model.reset_metrics()
            loss = float(model.train_on_batch(x[ids], y[ids]))
            assert np.isfinite(loss), 'Nonfinite training loss'
            state['offset'] += len(ids)
            state['loss_sum'] += loss * len(ids)
            session_steps += 1
            if pause_steps and session_steps >= pause_steps:
                pause('qa_requested_pause'); return
            if session_steps % 32 == 0:
                save()
                print(json.dumps({'epoch': epoch+1, 'examples': state['offset'],
                                  'training_count': len(order)}), flush=True)
        probabilities = []
        for start in range(0, len(val_ids), config['batch_size']):
            if STOP or time.time() >= stop_at:
                pause('signal_during_validation' if STOP else 'session_window_during_validation'); return
            probabilities.append(model(x[val_ids[start:start+config['batch_size']]], training=False).numpy())
        probability = np.concatenate(probabilities)
        assert np.isfinite(probability).all()
        labels = y[val_ids]
        loss = float(np.mean(-np.log(np.clip(probability[np.arange(len(labels)), labels], 1e-7, 1))))
        row = {'epoch': epoch+1, 'training_cross_entropy': state['loss_sum']/len(order),
            'development_cross_entropy': loss, 'development_accuracy': float(np.mean(labels == probability.argmax(axis=1)))}
        state['history'].append(row)
        improved = state['best_loss'] is None or loss < state['best_loss']
        if improved:
            state.update(best_loss=loss, best_epoch=epoch+1, wait=0)
        else:
            state['wait'] += 1
        state.update(epoch=epoch+1, offset=0, loss_sum=0.)
        save(best=improved)
        print(json.dumps(row), flush=True)
    state['status'] = 'complete'
    save()
    selected = load(state['best_snapshot'])
    predictions = []
    for start in range(0, len(val_ids), config['batch_size']):
        if STOP or time.time() >= stop_at:
            pause('signal_during_final_development' if STOP else 'session_window_during_final_development'); return
        predictions.append(selected(x[val_ids[start:start+config['batch_size']]], training=False).numpy())
    probability = np.concatenate(predictions)
    np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-6)
    np.savez_compressed(out/'development-predictions.npz', original_train_row=val_ids,
                        labels=y[val_ids], probabilities=probability)
    freeze = {'selection': 'minimum development cross entropy', 'best_epoch': state['best_epoch'],
        'best_development_cross_entropy': state['best_loss'], 'snapshot': state['best_snapshot'],
        'config_sha256': sha(out/'config.json'), 'official_test_scored': False,
        'qa': config['qa'], 'status': 'complete'}
    atomic_json(out/'selection-freeze.json', freeze)
    atomic_json(out/'result.json', {'status': 'complete', 'qa': config['qa'],
        'official_test_scored': False, 'completed_epochs': state['epoch'],
        'early_stopped': state['wait'] >= config['patience'], 'optimizer_steps': state['optimizer_steps'],
        'best_epoch': state['best_epoch'], 'development_cross_entropy': state['best_loss'],
        'development_accuracy': float(np.mean(y[val_ids] == probability.argmax(axis=1))),
        'development_count': len(val_ids), 'checkpoint_restoration_verified': True,
        'resume_restoration_verified': state['resume_restoration_verified'],
        'adaptations': config['adaptations'], 'history': state['history']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--deadline', help='Optional deadline for this session, including UTC offset')
    parser.add_argument('--total-seconds', type=float)
    parser.add_argument('--stop-at', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--stop-after-steps', type=int)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        worker(out, args.stop_after_steps, args.stop_at); return
    if not out.is_relative_to(ROOT/'outputs'):
        parser.error('Use a project outputs directory')
    if args.stop_after_steps and not args.qa:
        parser.error('The manual pause control is QA-only')
    # A nonblocking lock prevents duplicate corrected trainers, including competing resumes.
    lock = (ROOT/'outputs/forda-pooling-training.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another pooling-ablation trainer owns the compute slot')
    window = args.seconds if args.seconds is not None else (150 if args.qa else 1800)
    if not 0 < window <= 1800:
        parser.error('Session window must be positive and at most 1800 seconds')
    if args.deadline:
        deadline = datetime.fromisoformat(args.deadline)
        if deadline.tzinfo is None:
            parser.error('Deadline must include timezone offset')
        window = min(window, deadline.timestamp() - time.time() - 20)
        if window <= 0:
            parser.error('Session deadline reached; no worker started')
    if args.resume:
        config = json.loads((out/'config.json').read_text())
        for key, value in [('epochs', args.epochs), ('batch_size', args.batch_size), ('total_seconds', args.total_seconds)]:
            if value is not None and value != config[key]:
                parser.error('Cannot change a resumed run: ' + key)
        if args.qa != config['qa']:
            parser.error('Cannot change QA mode')
        if json.loads((out/'state.json').read_text())['status'] == 'complete':
            parser.error('Run is already complete; preserve the result')
        if bindings() != config['bindings']:
            parser.error('Source/data/runtime changed since creation')
    else:
        if out.exists():
            parser.error('Refusing to overwrite existing evidence')
        epochs = args.epochs if args.epochs is not None else (2 if args.qa else 150)
        batch = args.batch_size if args.batch_size is not None else 8
        total = args.total_seconds if args.total_seconds is not None else (600 if args.qa else 54000)
        if not 1 <= epochs <= 150 or not 1 <= batch <= 8 or not 0 < total <= 54000:
            parser.error('Limits: 150 epochs, batch8, 15 cumulative hours')
        config = {'epochs': epochs, 'batch_size': batch, 'total_seconds': total,
            'variant': 'pooling-ablation-channels-first',
            'qa': args.qa, 'patience': 10, 'seed': 401, 'bindings': bindings(),
            'adaptations': ['one explicit source change: channels_first global pooling retains 500 temporal features',
                'singleton-channel normalization remains; no claim of learned attention',
                'batch8 rather than upstream batch64',
                'stratified official TRAIN-only 2880/721 split rather than validation_split',
                'explicit per-epoch NumPy shuffle seeded 401+epoch',
                'eager TensorFlow training to avoid process-retrace numerical divergence',
                'train_on_batch loop with per-batch metric reset and weighted epoch mean',
                'pinned-source model reconstruction with explicit model/Adam/dropout variable restoration']}
        out.mkdir(parents=True)
        atomic_json(out/'config.json', config)
    previous = json.loads((out/'control.json').read_text()) if (out/'control.json').exists() else {}
    prior = previous.get('wall_seconds', 0)
    remaining = config['total_seconds'] - prior
    if remaining <= 20:
        parser.error('Cumulative run budget exhausted; no worker started')
    window = min(window, remaining - 20)
    session = out/'sessions'/datetime.now().astimezone().strftime('%Y%m%dT%H%M%S%f%z')
    session.mkdir(parents=True)
    started = time.time()
    atomic_json(session/'launch.json', {'started_at': datetime.now().astimezone().isoformat(),
        'supervisor_pid': os.getpid(), 'resume': args.resume, 'window_seconds': window,
        'deadline': args.deadline, 'prior_wall_seconds': prior, 'total_budget': config['total_seconds']})
    command = [sys.executable, '-B', __file__, '--output', str(out), '--worker',
               '--stop-at', str(started + window)]
    if args.stop_after_steps:
        command += ['--stop-after-steps', str(args.stop_after_steps)]
    control = supervise(command, out, prior + window + 15, 3000)
    atomic_json(session/'receipt.json', {**control, 'session_wall_seconds': time.time()-started,
        'worker_result': json.loads((out/'result.json').read_text())})
    print(json.dumps({'output': str(out), **control}, indent=2))
    if control['status'] not in {'complete', 'paused'} or control['termination_reason']:
        sys.exit(1)


if __name__ == '__main__':
    main()
