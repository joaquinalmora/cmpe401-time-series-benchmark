"""Bounded M/P/A/AP FordA study, with source-bound short-session continuation.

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
from run_weather import atomic_json, sha
import subprocess
import psutil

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
        'model_builder_sha256': sha(ROOT/'scripts/forda_study_models.py'),
        'versions': {name: metadata.version(name) for name in ('tensorflow', 'keras', 'numpy')}}


def worker(out, pause_steps, stop_at, finalize_only=False):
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

    from forda_study_models import build_model
    model = build_model(config['arm'], seed=401)
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='sparse_categorical_crossentropy', run_eagerly=True)
    model.optimizer.build(model.trainable_variables)
    seed_layout = [{'index': i, 'path': v.path, 'shape': list(v.shape), 'dtype': str(v.dtype)}
                   for i, v in enumerate(model.variables) if 'seed_generator' in v.path]
    assert len(seed_layout) == (1 if config['arm']=='M' else 9), 'Dropout state layout differs from frozen arm'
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
            'status': 'paused', 'resume_restoration_verified': False, 'arm': config['arm'],
            'parameters': model.count_params()}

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

    if finalize_only:
        assert state['epoch']>=config['epochs'] or state['wait']>=config['patience'], 'Training is not finished'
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
    state['status'] = 'finalizing'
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
        'adaptations': config['adaptations'], 'history': state['history'],
        'arm': config['arm'], 'parameters': model.count_params()})
    state['status']='complete'
    atomic_json(out/'state.json',state)


def supervise_study(command, out, cumulative_cap):
    """Independent monitor; parent signals retain checkpoint and runtime receipts."""
    previous=json.loads((out/'control.json').read_text()) if (out/'control.json').exists() else {}
    prior=previous.get('wall_seconds',0);peak=previous.get('peak_tree_rss_bytes',0)
    interrupted=False
    def stop_parent(signum,frame):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGTERM,stop_parent);signal.signal(signal.SIGINT,stop_parent)
    start=time.monotonic();reason=None
    with (out/'worker.log').open('a') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        monitored=psutil.Process(child.pid)
        active={'supervisor_pid':os.getpid(),'worker_pid':child.pid,'worker_create_time':monitored.create_time(),
            'started_at':datetime.now().astimezone().isoformat(),'cumulative_cap':cumulative_cap}
        atomic_json(out/'active-process.json',active)
        while child.poll() is None:
            try:
                tree=[monitored]+monitored.children(recursive=True)
                rss=sum(p.memory_info().rss for p in tree if p.is_running());peak=max(peak,rss)
            except psutil.NoSuchProcess:
                rss=0
            if rss>3000000000:reason='memory'
            elif time.monotonic()-start>=max(0,cumulative_cap-prior-20):reason='timeout'
            elif interrupted:reason='parent_signal'
            if reason:
                try:
                    os.killpg(child.pid,signal.SIGTERM)
                    grace=max(.1,min(15,cumulative_cap-prior-(time.monotonic()-start)-2))
                    child.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.1)
        returncode=child.wait()
    result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
    status=result.get('status','incomplete')
    if returncode or reason not in {None,'parent_signal'}:status='incomplete'
    control={'status':status,'termination_reason':reason or ('worker_error' if returncode else None),
        'returncode':returncode,'wall_seconds':prior+time.monotonic()-start,'peak_tree_rss_bytes':peak,
        'limits':{'cumulative_wall_seconds':cumulative_cap,'memory_mb':3000,'cpu_threads':2,'poll_seconds':.1,'grace_seconds':15},
        'compute':'local CPU only; no paid compute'}
    atomic_json(out/'control.json',control);result.update(control);atomic_json(out/'result.json',result)
    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=['M','P','A','AP'])
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--deadline', help='Optional deadline for this session, including UTC offset')
    parser.add_argument('--total-seconds', type=float)
    parser.add_argument('--stop-at', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--finalize-only', action='store_true')
    parser.add_argument('--resume-interrupted', action='store_true')
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--stop-after-steps', type=int)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        worker(out, args.stop_after_steps, args.stop_at, args.finalize_only); return
    if not out.is_relative_to(ROOT/'outputs'):
        parser.error('Use a project outputs directory')
    if (args.finalize_only or args.resume_interrupted) and not args.resume:
        parser.error('Recovery flags require --resume')
    if args.stop_after_steps and not args.qa:
        parser.error('The manual pause control is QA-only')
    # A nonblocking lock prevents duplicate corrected trainers, including competing resumes.
    lock = (ROOT/'outputs/forda-study-training.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another study trainer owns the compute slot')
    window = args.seconds if args.seconds is not None else (150 if args.qa else 1800)
    if not 30 < window <= 1800:
        parser.error('Session cap must exceed 30 seconds and be at most 1800 seconds')
    if args.deadline:
        deadline = datetime.fromisoformat(args.deadline)
        if deadline.tzinfo is None:
            parser.error('Deadline must include timezone offset')
        window = min(window, deadline.timestamp() - time.time() - 20)
        if window <= 0:
            parser.error('Session deadline reached; no worker started')
    if args.resume:
        config = json.loads((out/'config.json').read_text())
        if args.arm is not None and args.arm != config['arm']:
            parser.error('Cannot change arm on resume')
        if config['plan'] and sha(Path(config['plan'])) != config['plan_sha256']:
            parser.error('Study plan changed')
        sessions = sorted((out/'sessions').glob('*/launch.json'))
        if sessions and not (sessions[-1].parent/'receipt.json').exists():
            parser.error('Previous session has no supervisor receipt; audit before resuming')
        for key, value in [('epochs', args.epochs), ('batch_size', args.batch_size), ('total_seconds', args.total_seconds)]:
            if value is not None and value != config[key]:
                parser.error('Cannot change a resumed run: ' + key)
        if args.qa != config['qa']:
            parser.error('Cannot change QA mode')
        saved_state=json.loads((out/'state.json').read_text())
        if saved_state['status']=='complete':
            parser.error('Run is already complete; preserve the result')
        prior_result=json.loads((out/'result.json').read_text())
        normal=prior_result['status']=='paused' and str(prior_result.get('reason','')).startswith('session_window') and prior_result.get('termination_reason') is None and prior_result.get('returncode')==0
        qa_pause=config['qa'] and prior_result['status']=='paused' and prior_result.get('reason')=='qa_requested_pause' and prior_result.get('returncode')==0
        training_done=saved_state['epoch']>=config['epochs'] or saved_state['wait']>=config['patience']
        finalize_retry=args.finalize_only and saved_state['status']=='finalizing' and training_done and prior_result.get('termination_reason')=='worker_error'
        explicit_interrupt=args.resume_interrupted and prior_result['status']=='paused' and str(prior_result.get('reason','')).startswith('signal') and prior_result.get('termination_reason') in {None,'parent_signal'} and prior_result.get('returncode')==0
        if not (normal or qa_pause or finalize_retry or explicit_interrupt):
            parser.error('Previous session is not a healthy window pause; inspect before explicit recovery')
        if args.finalize_only and not training_done:
            parser.error('Finalization recovery cannot train additional epochs')
        if bindings() != config['bindings']:
            parser.error('Source/data/runtime changed since creation')
    else:
        if out.exists():
            parser.error('Refusing to overwrite existing evidence')
        if args.arm is None:
            parser.error('A fresh run requires --arm')
        epochs = args.epochs if args.epochs is not None else (2 if args.qa else 50)
        batch = args.batch_size if args.batch_size is not None else 8
        total = args.total_seconds if args.total_seconds is not None else (600 if args.qa else 3600)
        plan = None
        if not args.qa:
            if args.plan is None:
                parser.error('Production requires a frozen post-pilot study plan')
            plan = json.loads(args.plan.read_text())
            assert plan['status']=='frozen_after_timing_pilots'
            assert plan['model_builder_sha256']==sha(ROOT/'scripts/forda_study_models.py')
            assert plan['arms']==['M','P','A','AP'] and plan['seed']==401 and plan['patience']==10
            assert 0 < plan['aggregate_seconds'] <= 14400
            assert sum(plan['arm_budget_seconds'].values()) <= plan['aggregate_seconds']
            if out != Path(plan['output_root'])/args.arm:
                parser.error('Output must match the frozen study arm directory')
            for key, supplied, required in [('epochs',args.epochs,plan['epochs']),('batch',args.batch_size,plan['batch_size']),('total_seconds',args.total_seconds,plan['arm_budget_seconds'][args.arm])]:
                if supplied is not None and supplied != required:
                    parser.error('Arguments differ from study plan: '+key)
            epochs, batch, total = plan['epochs'], plan['batch_size'], plan['arm_budget_seconds'][args.arm]
        if not 1 <= epochs <= 50 or not 1 <= batch <= 8 or not 0 < total <= 14400:
            parser.error('Limits: 50 epochs, batch8, four aggregate hours')
        config = {'epochs': epochs, 'batch_size': batch, 'total_seconds': total,
            'arm': args.arm, 'variant': 'attention-control-study',
            'plan': str(args.plan.resolve()) if args.plan else None,
            'plan_sha256': sha(args.plan) if args.plan else None,
            'qa': args.qa, 'patience': 10, 'seed': 401, 'bindings': bindings(),
            'adaptations': ['new explicitly controlled M/P/A/AP architecture, not an unchanged upstream reproduction',
                'TRAIN-only stratified 2880/721 protocol; seed401, batch8, Adam1e-4',
                'eager training and deterministic per-epoch shuffle401+epoch',
                'all model/optimizer/dropout states restored explicitly',
                'selection by minimum development cross entropy; TEST remains unscored']}
        out.mkdir(parents=True)
        atomic_json(out/'config.json', config)
    previous = json.loads((out/'control.json').read_text()) if (out/'control.json').exists() else {}
    prior = previous.get('wall_seconds', 0)
    remaining = config['total_seconds'] - prior
    if config['plan']:
        plan = json.loads(Path(config['plan']).read_text())
        used = sum(json.loads((Path(plan['output_root'])/arm/'control.json').read_text())['wall_seconds']
            for arm in plan['arms'] if (Path(plan['output_root'])/arm/'control.json').exists())
        remaining = min(remaining, plan['aggregate_seconds'] - used)
    if remaining <= 30:
        parser.error('Cumulative run budget exhausted; no worker started')
    window = min(window, remaining)
    session = out/'sessions'/datetime.now().astimezone().strftime('%Y%m%dT%H%M%S%f%z')
    session.mkdir(parents=True)
    started = time.time()
    atomic_json(session/'launch.json', {'started_at': datetime.now().astimezone().isoformat(),
        'supervisor_pid': os.getpid(), 'resume': args.resume, 'window_seconds': window,
        'deadline': args.deadline, 'prior_wall_seconds': prior, 'total_budget': config['total_seconds']})
    command = [sys.executable, '-B', __file__, '--output', str(out), '--worker',
               '--stop-at', str(started + window - 25)]
    if args.stop_after_steps:
        command += ['--stop-after-steps', str(args.stop_after_steps)]
    if args.finalize_only:
        command += ['--finalize-only']
    control = supervise_study(command, out, prior + window)
    atomic_json(session/'receipt.json', {**control, 'session_wall_seconds': time.time()-started,
        'worker_result': json.loads((out/'result.json').read_text())})
    print(json.dumps({'output': str(out), **control}, indent=2))
    if control['status'] not in {'complete', 'paused'} or control['termination_reason'] not in {None,'parent_signal'}:
        sys.exit(1)


if __name__ == '__main__':
    main()
