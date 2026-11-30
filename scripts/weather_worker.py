"""One-batch-at-a-time weather training; atomic whole-model resume checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1',
                  TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                  TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2',
                  TF_ENABLE_ONEDNN_OPTS='0', TF_DETERMINISTIC_OPS='1',
                  KERAS_HOME=str(ROOT/'data/keras-cache'))
STOP = False


def signal_stop(signum, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, signal_stop)
signal.signal(signal.SIGINT, signal_stop)


def atomic_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def time_features(times_ns):
    """Hour-of-day and day-of-year sine/cosine pairs from naive MEZ timestamps (round 2)."""
    import numpy as np
    hours = times_ns.astype('float64') / 3.6e12
    days = times_ns.astype('float64') / 8.64e13
    hour = 2*np.pi*np.mod(hours, 24)/24
    year = 2*np.pi*np.mod(days, 365.2425)/365.2425
    return np.stack([np.sin(hour), np.cos(hour), np.sin(year), np.cos(year)], axis=1).astype('float32')


def weights_sha(model):
    return hashlib.sha256(b''.join(a.tobytes() for a in model.get_weights())).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stop-after-batches', type=int)
    args = parser.parse_args()
    output = args.output
    config = json.loads((output/'config.json').read_text())
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    import numpy as np
    import pandas as pd
    keras.utils.set_random_seed(config['seed'])
    protocol = Path(config['protocol'])
    data = np.load(protocol/'protocol-data.npz')
    description = json.loads((protocol/'protocol.json').read_text())
    if config['variant'] == 'raw':
        raw = pd.read_csv(ROOT/'data/jena/jena_climate_2009_2016.csv')
        values = raw[description['weather']['feature_names']].to_numpy(dtype='float64')
        split = int(.715 * len(values))
        mean = values[:split].mean(axis=0)
        std = values[:split].std(axis=0)
        features = ((values-mean)/std).astype('float32')
        times = pd.to_datetime(raw['Date Time'], format='%d.%m.%Y %H:%M:%S').to_numpy(dtype='datetime64[ns]').astype('int64')
        train_ids = np.arange(split-714)
        val_ids = split + np.arange(len(values)-split-792-714)
        offsets = np.arange(0, 720, 6)
        target_offset = 792
        input_last_offset = 714
        track = 'supplied raw-example reproduction; 13-hour nominal row-index horizon'
        adaptations = ['custom deterministic chronological train_on_batch loop instead of tf.data/model.fit',
                       'CPU two threads, seed 401, external resource caps and resumable checkpoints',
                       'best development checkpoint scored; final epoch checkpoint also retained',
                       'raw anomalies/sentinel values and row indexing preserved; no cleaning']
        del raw, values
    else:
        mean, std = data['mean'], data['std']
        features = ((data['weather_features']-mean)/std).astype('float32')
        times = data['time_ns']
        train_ids, val_ids = data['weather_train'], data['weather_validation']
        offsets = np.arange(-config['context']+1, 1)
        target_offset = 12
        input_last_offset = 0
        track = 'controlled cleaned benchmark; exact 12-hour target'
        adaptations = ['batched chronological train_on_batch loop; fixed same order for all variants',
                       'CPU two threads, seed 401, external caps and resumable checkpoints']
        assert np.all(times[train_ids+12]-times[train_ids] == 12*3600*10**9)
        assert np.all(times[val_ids+12]-times[val_ids] == 12*3600*10**9)
        train_end = np.datetime64('2014-01-01', 'ns').astype('int64')
        test_start = np.datetime64('2015-01-01', 'ns').astype('int64')
        assert np.all(times[train_ids+12] < train_end)
        assert np.all((times[val_ids+12] >= train_end) & (times[val_ids+12] < test_start))
    if config['sample_limit']:
        train_ids = train_ids[:config['sample_limit']]
        val_ids = val_ids[:config['sample_limit']]
    train_targets = times[train_ids+target_offset]
    val_targets = times[val_ids+target_offset]
    assert not set(train_targets.tolist()) & set(val_targets.tolist())
    target_hash = {k: hashlib.sha256(v.tobytes()).hexdigest()
                   for k, v in [('train', train_targets), ('development', val_targets)]}

    use_time = config.get('time_features', False)
    change_target = config.get('change_target', False)
    clock = time_features(times) if use_time else None

    def batch(ids):
        x = features[ids[:,None]+offsets]
        if use_time:
            x = np.concatenate([x, clock[ids[:,None]+offsets]], axis=2)
        y = features[ids+target_offset, 1:2]
        if change_target:
            y = y - features[ids+input_last_offset, 1:2]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite weather batch')
        return x, y

    if (output/'state.json').exists():
        state = json.loads((output/'state.json').read_text())
        model = keras.models.load_model(output/state['checkpoint'])
        assert int(model.optimizer.iterations.numpy()) == state['optimizer_steps']
    else:
        inputs = keras.Input(shape=(config['context'], 11 if use_time else 7))
        hidden = inputs
        for _ in range(config.get('layers', 1) - 1):
            hidden = keras.layers.LSTM(config['units'], return_sequences=True)(hidden)
            hidden = keras.layers.Dropout(config['dropout'])(hidden)
        model = keras.Model(inputs, keras.layers.Dense(1)(keras.layers.LSTM(config['units'])(hidden)))
        model.compile(optimizer=keras.optimizers.Adam(config['learning_rate']), loss='mse')
        state = {'epoch': 0, 'batch': 0, 'train_loss_sum': 0., 'train_count': 0,
                 'history': [], 'best_loss': None, 'best_checkpoint': None,
                 'selected_epoch': None, 'wait': 0, 'complete': False,
                 'checkpoint_serial': 0, 'initial_weights_sha256': weights_sha(model)}

    def save(best=False):
        state['checkpoint_serial'] += 1
        filename = f"checkpoint-{state['checkpoint_serial']:04d}.keras"
        temp = output / ('pending-' + filename)
        model.save(temp)
        os.replace(temp, output/filename)
        state['checkpoint'] = filename
        state['optimizer_steps'] = int(model.optimizer.iterations.numpy())
        if best:
            state['best_checkpoint'] = filename
        atomic_json(output/'state.json', state)
        # Preserve current and selected best; retire only older committed generations.
        retained = {state['checkpoint'], state['best_checkpoint']}
        for old in output.glob('checkpoint-*.keras'):
            if old.name not in retained:
                old.unlink()

    def metrics(y, p):
        delta = (p-y).astype('float64')
        return {'mae_celsius': float(np.mean(np.abs(delta))*std[1]),
                'rmse_celsius': float(np.sqrt(np.mean(delta**2))*std[1]),
                'normalized_mse': float(np.mean(delta**2))}

    def evaluate(current, export=False, interruptible=True):
        predictions, targets, persistence = [], [], []
        for start in range(0, len(val_ids), config['batch']):
            if STOP and interruptible:
                return None
            ids = val_ids[start:start+config['batch']]
            x, y = batch(ids)
            p = current(x, training=False).numpy()
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite predictions')
            if change_target:
                last = features[ids+input_last_offset, 1:2]
                p, y = p + last, y + last
            predictions.append(p[:,0]); targets.append(y[:,0])
            persistence.append(features[ids+input_last_offset,1])
        y, p, reference = (np.concatenate(a) for a in [targets, predictions, persistence])
        score = metrics(y, p)
        if export:
            np.savez_compressed(output/'development-predictions.npz', target_time_ns=val_targets,
                                target_celsius=y*std[1]+mean[1], prediction_celsius=p*std[1]+mean[1],
                                persistence_celsius=reference*std[1]+mean[1])
        return score, metrics(y, reference)

    batches = int(np.ceil(len(train_ids)/config['batch']))
    updates_this_invocation = 0
    last_save = time.monotonic()
    if not (output/'state.json').exists():
        save()
    while state['epoch'] < config['epochs'] and not state['complete']:
        while state['batch'] < batches:
            if STOP:
                break
            start = state['batch'] * config['batch']
            ids = train_ids[start:start+config['batch']]
            x, y = batch(ids)
            model.reset_metrics()
            loss = float(model.train_on_batch(x, y))
            if not np.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            state['train_loss_sum'] += loss * len(ids)
            state['train_count'] += len(ids)
            state['batch'] += 1
            updates_this_invocation += 1
            if state['batch'] % 32 == 0 or time.monotonic()-last_save >= 10:
                save(); last_save = time.monotonic()
            if args.stop_after_batches and updates_this_invocation >= args.stop_after_batches:
                signal_stop(None, None)
        if STOP:
            break
        evaluated = evaluate(model)
        if evaluated is None:
            break
        score, _ = evaluated
        row = {'epoch': state['epoch']+1,
               'training_mse': state['train_loss_sum']/state['train_count'],
               'development_mse': score['normalized_mse'],
               'development_mae_celsius': score['mae_celsius']}
        state['history'].append(row)
        improved = state['best_loss'] is None or score['normalized_mse'] < state['best_loss']
        if improved:
            state['best_loss'] = score['normalized_mse']
            state['selected_epoch'] = state['epoch']+1
            state['wait'] = 0
        else:
            state['wait'] += 1
        state['epoch'] += 1
        state['batch'] = 0
        state['train_loss_sum'] = 0.
        state['train_count'] = 0
        state['complete'] = state['epoch'] >= config['epochs'] or state['wait'] >= config['patience']
        save(best=improved)
        print(json.dumps(row), flush=True)
    save()
    result = {'status': 'complete' if state['complete'] else 'paused', 'qa': config['qa'],
              'track': track, 'recipe_adaptations': adaptations, 'configuration': config,
              'train_examples': len(train_ids), 'development_examples': len(val_ids),
              'target_ids_sha256': target_hash, 'official_test_scored': False,
              'optimizer_steps': int(model.optimizer.iterations.numpy()),
              'checkpoint_optimizer_steps': state['optimizer_steps'],
              'completed_epochs': state['epoch'], 'partial_epoch_batches': state['batch'],
              'selected_epoch': state['selected_epoch'], 'history': state['history'],
              'weights_changed': weights_sha(model) != state['initial_weights_sha256'],
              'finite_results': True, 'versions': {'tensorflow': tf.__version__, 'keras': keras.__version__, 'numpy': np.__version__}}
    check_x, _ = batch(val_ids[:8])
    reloaded = keras.models.load_model(output/state['checkpoint'])
    np.testing.assert_allclose(model(check_x, training=False).numpy(), reloaded(check_x, training=False).numpy(), rtol=0, atol=0)
    result['reload_predictions_match'] = True
    if state['complete']:
        best = keras.models.load_model(output/state['best_checkpoint'])
        result['development_metrics'], result['persistence_metrics'] = evaluate(best, export=True, interruptible=False)
        result['selected_checkpoint'] = state['best_checkpoint']
        result['selected_checkpoint_sha256'] = hashlib.sha256((output/state['best_checkpoint']).read_bytes()).hexdigest()
    atomic_json(output/'result.json', result)
    print(json.dumps({'status': result['status'], 'epochs': state['epoch'], 'optimizer_steps': result['optimizer_steps']}), flush=True)


if __name__ == '__main__':
    main()
