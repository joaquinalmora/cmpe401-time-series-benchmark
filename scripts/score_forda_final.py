"""Freeze, preflight, assess once, or recover FordA metrics from full-precision caches."""
import argparse
from datetime import datetime
import fcntl
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import psutil
from run_weather import atomic_json, sha
ROOT = Path(__file__).resolve().parents[1]
ARMS = ['M', 'P', 'A', 'AP']


def runtime():
    return {name: metadata.version(name) for name in ('tensorflow', 'keras', 'numpy')}


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT/'scripts/forda_study_models.py', ROOT/'scripts/run_forda_study.py', ROOT/'scripts/run_weather.py']}


def require_identity_exited(pid, created):
    try:
        process = psutil.Process(pid)
        assert abs(process.create_time()-created) > .01 or process.status() == psutil.STATUS_ZOMBIE, 'A recorded owned process is still alive'
    except psutil.NoSuchProcess:
        pass


def require_workers_exited(study):
    receipts = [study/arm/'active-process.json' for arm in ARMS]
    receipts.append(ROOT/'outputs/forda-pooling-20261015/active-process.json')
    for path in receipts:
        if path.exists():
            active = json.loads(path.read_text())
            require_identity_exited(active['worker_pid'], active['worker_create_time'])


def require_ended(queue):
    assert queue['status'] in {'complete', 'paused', 'budget_exhausted'}, 'Training queue not safely ended; failed queues require a separate inspected clearance before final assessment'
    if 'cleanup' in queue:
        assert queue['cleanup']['clean'] and not queue['cleanup']['remaining_pids'], 'Uncertain training cleanup'
    if 'active_supervisor_pid' in queue:
        require_identity_exited(queue['active_supervisor_pid'], queue['active_supervisor_create_time'])
    if 'pid' in queue:
        try:
            process = psutil.Process(queue['pid'])
            assert abs(process.create_time()-queue['process_create_time']) > .01 or process.status() == psutil.STATUS_ZOMBIE, 'Training queue is alive'
        except psutil.NoSuchProcess:
            pass


def freeze(study, baseline, output, qa):
    assert output.is_relative_to(ROOT/'outputs'), 'Use a project output directory'
    assert not output.exists(), 'Preserve existing assessment identity'
    plan = json.loads((study/'plan.json').read_text())
    assert qa == plan['qa']
    if not qa:
        assert plan['model_builder_sha256'] == sha(ROOT/'scripts/forda_study_models.py'), 'Model semantics changed since training'
        assert plan['bindings']['versions'] == runtime(), 'Training/evaluation runtime differs'
    require_ended(json.loads((study/'queue-state.json').read_text()))
    require_workers_exited(study)
    models, missing = [], []
    for name in ARMS + ['original']:
        folder = baseline if name == 'original' else study/name
        if not (folder/'state.json').exists():
            missing.append({'name': name, 'reason': 'no committed state'})
            continue
        state = json.loads((folder/'state.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        config = json.loads((folder/'config.json').read_text())
        assert config['qa'] == qa and not result.get('official_test_scored', False)
        if not state['best_snapshot'] or not state['history']:
            missing.append({'name': name, 'reason': 'no complete development evaluation'})
            continue
        best = min(state['history'], key=lambda row: row['development_cross_entropy'])
        assert best['epoch'] == state['best_epoch'] and best['development_cross_entropy'] == state['best_loss']
        snap = state['best_snapshot']
        for kind in ['checkpoint', 'variables']:
            assert sha(folder/snap[kind+'_file']) == snap[kind+'_sha256']
        complete = result['status'] == 'complete' and state['status'] == 'complete'
        if name == 'original':
            assert complete, 'Historical baseline must remain verified complete'
        if complete:
            selected = json.loads((folder/'selection-freeze.json').read_text())
            assert selected['snapshot'] == snap and selected['config_sha256'] == sha(folder/'config.json')
        if not qa and name != 'original':
            assert config['plan_sha256'] == sha(study/'plan.json') and config['arm'] == name
            assert config['bindings']['raw_train_sha256'] == plan['bindings']['raw_train_sha256']
            assert config['bindings']['model_builder_sha256'] == plan['model_builder_sha256']
            assert config['bindings']['versions'] == runtime()
        evidence = {str(folder/file): sha(folder/file) for file in ['config.json','state.json','result.json']}
        if (folder/'selection-freeze.json').exists():
            evidence[str(folder/'selection-freeze.json')] = sha(folder/'selection-freeze.json')
        models.append({'name': name, 'run_status': 'complete' if complete else 'partial',
                       'completed_epochs': state['epoch'], 'selected_epoch': state['best_epoch'],
                       'development_cross_entropy': state['best_loss'], 'checkpoint': str(folder/snap['checkpoint_file']),
                       'checkpoint_sha256': snap['checkpoint_sha256'], 'variables': str(folder/snap['variables_file']),
                       'variables_sha256': snap['variables_sha256'], 'evidence_sha256': evidence})
    eligible = [m for m in models if m['name'] in ARMS]
    assert eligible, 'No eligible development checkpoint'
    candidate = min(eligible, key=lambda m: (m['development_cross_entropy'], ARMS.index(m['name'])))['name']
    if qa:
        data = Path(plan['qa_data']);data_hash = sha(data);count = 8
    else:
        audit = json.loads((ROOT/'reports/data-audit.json').read_text())
        entry = next(row for row in audit['files'] if row['path'] == 'data/forda/FordA_TEST.tsv')
        data = ROOT/entry['path'];data_hash = entry['sha256'];count = 1320
    manifest = {'status': 'frozen_before_TEST', 'frozen_at': datetime.now().astimezone().isoformat(), 'qa': qa,
                'study': str(study), 'study_plan_sha256': sha(study/'plan.json'), 'queue_state_sha256': sha(study/'queue-state.json'), 'models': models, 'missing': missing,
                'excluded': [{'name': 'pooling-only ablation', 'reason': 'intentionally partial mechanism diagnostic; M supplies the cleaner reference'}],
                'candidate': candidate, 'candidate_rule': 'minimum development CE; exact ties M,P,A,AP; original excluded',
                'data': str(data), 'data_sha256': data_hash, 'count': count, 'batch_size': 8,
                'input': 'original row order, float32 (500,1), no new normalization', 'labels': '-1 -> 0, +1 -> 1',
                'inference': 'training=False; argmax ties class0; no fitting or threshold choice',
                'primary_metric': 'accuracy correct/count', 'secondary_metrics': 'clipped CE (1e-7,1), class recall, confusion rows true/columns predicted',
                'uncertainty': '95% Wilson interval, conditional on fixed model and independent test rows; not training-seed variability',
                'contrasts': [['AP','P'],['AP','A'],['AP','M']], 'majority_class_from_TRAIN': 0,
                'cpu_threads': 2, 'sampled_memory_bytes': 3000000000, 'aggregate_seconds': 900, 'model_seconds': 300,
                'runtime': runtime(), 'source_sha256': sources(), 'development_closed': True,
                'failure_policy': 'Durable claim and per-model started marker; cache-only recovery. Never repeat a started pass with missing cache. No final-score retuning.'}
    output.mkdir(parents=True)
    atomic_json(output/'manifest.json', manifest)
    atomic_json(output/'freeze-receipt.json', {'manifest_sha256': sha(output/'manifest.json'), 'official_test_scored': False})


def load_manifest(assessment, qa, verify_models=True):
    manifest = json.loads((assessment/'manifest.json').read_text())
    assert manifest['qa'] == qa and manifest['development_closed']
    assert sha(assessment/'manifest.json') == json.loads((assessment/'freeze-receipt.json').read_text())['manifest_sha256'], 'Manifest changed'
    assert sources() == manifest['source_sha256'] and runtime() == manifest['runtime'], 'Frozen source/runtime changed'
    assert sha(Path(manifest['study'])/'plan.json') == manifest['study_plan_sha256']
    if verify_models:
        study = Path(manifest['study'])
        assert sha(study/'queue-state.json') == manifest['queue_state_sha256']
        require_ended(json.loads((study/'queue-state.json').read_text()))
        require_workers_exited(study)
        for model in manifest['models']:
            assert sha(model['checkpoint']) == model['checkpoint_sha256']
            assert sha(model['variables']) == model['variables_sha256']
            for path, expected in model['evidence_sha256'].items():
                assert sha(path) == expected
    return manifest


def atomic_npz(path, **arrays):
    import numpy as np
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def worker(assessment, name, synthetic):
    os.environ.update(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2',
                      OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2', TF_ENABLE_ONEDNN_OPTS='0')
    import numpy as np
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    import forda_study_models  # Registers FixedPosition before archive loading.
    manifest = json.loads((assessment/'manifest.json').read_text())
    model_info = next(m for m in manifest['models'] if m['name'] == name)
    assert sha(model_info['checkpoint']) == model_info['checkpoint_sha256']
    if synthetic:
        x = np.random.default_rng(401).normal(size=(8,500,1)).astype('float32')
        labels = np.array([0,1]*4, dtype='int32')
    else:
        claim = assessment/'assessment.claim' if manifest['qa'] else ROOT/'outputs/forda-final.claim'
        assert claim.exists() and json.loads(claim.read_text())['manifest_sha256'] == sha(assessment/'manifest.json')
        assert (assessment/name/'pass-started.json').exists()
        assert sha(manifest['data']) == manifest['data_sha256']
        if manifest['qa']:
            data = np.load(manifest['data']);x,labels = data['x'],data['labels']
        else:
            data = np.loadtxt(manifest['data'], delimiter='\t')
            assert data.shape == (1320,501) and set(data[:,0]) == {-1,1}
            x,labels = data[:,1:,None].astype('float32'),(data[:,0] == 1).astype('int32')
        assert len(x) == manifest['count']
    assert x.shape == (len(labels),500,1) and x.dtype == np.float32 and np.isfinite(x).all()
    model = keras.models.load_model(model_info['checkpoint'], compile=False)
    probabilities = np.concatenate([model(x[start:start+8], training=False).numpy() for start in range(0,len(x),8)])
    assert probabilities.shape == (len(labels),2) and np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    folder = assessment/'preflight'/name if synthetic else assessment/name
    cache = folder/'predictions.npz'
    atomic_npz(cache, original_row=np.arange(len(labels)), labels=labels, probabilities=probabilities)
    atomic_json(folder/'cache-receipt.json', {'sha256': sha(cache), 'count': len(labels), 'model_sha256': model_info['checkpoint_sha256'], 'synthetic': synthetic})
    atomic_json(folder/'result.json', {'status': 'complete', 'inference_complete': True, 'synthetic': synthetic})


def supervise_pass(command, folder, seconds):
    # The training monitor owns signals only while its model child exists.
    # Restore the outer stop handler so a between-pass interruption cannot be lost.
    from run_forda_study import supervise_study
    previous = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        return supervise_study(command, folder, seconds)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def preflight(assessment, qa):
    manifest = load_manifest(assessment, qa)
    for model in manifest['models']:
        folder = assessment/'preflight'/model['name']
        assert not folder.exists(), 'Preserve prior preflight evidence'
        folder.mkdir(parents=True)
        command = [sys.executable,'-B',__file__,'_worker','--assessment',str(assessment),'--name',model['name'],'--synthetic']
        control = supervise_pass(command, folder, 150)
        assert control['status'] == 'complete' and control['termination_reason'] is None, 'Preflight failed'
        receipt = json.loads((folder/'cache-receipt.json').read_text())
        assert receipt['synthetic'] and receipt['sha256'] == sha(folder/'predictions.npz')
    atomic_json(assessment/'preflight-receipt.json', {'passed': True, 'manifest_sha256': sha(assessment/'manifest.json'), 'models': [m['name'] for m in manifest['models']]})


def evaluate(assessment, qa, continue_pending):
    manifest = load_manifest(assessment, qa)
    preflight_receipt = json.loads((assessment/'preflight-receipt.json').read_text())
    assert preflight_receipt['passed'] and preflight_receipt['manifest_sha256'] == sha(assessment/'manifest.json')
    assert sha(manifest['data']) == manifest['data_sha256'], 'Evaluation data changed'
    claim = assessment/'assessment.claim' if qa else ROOT/'outputs/forda-final.claim'
    if claim.exists():
        assert continue_pending, 'Final assessment already claimed; cache-only reporting or inspected never-started continuation only'
        assert json.loads(claim.read_text())['manifest_sha256'] == sha(assessment/'manifest.json')
    else:
        assert not continue_pending, 'No assessment to continue'
        with claim.open('x') as stream:
            json.dump({'manifest_sha256': sha(assessment/'manifest.json'), 'assessment': str(assessment), 'claimed_at': datetime.now().astimezone().isoformat()}, stream)
            stream.flush();os.fsync(stream.fileno())
    start = time.monotonic()
    prior = sum(json.loads((assessment/m['name']/'control.json').read_text())['wall_seconds'] for m in manifest['models'] if (assessment/m['name']/'control.json').exists())
    for model in manifest['models']:
        folder = assessment/model['name']
        if (folder/'pass-started.json').exists():
            assert (folder/'predictions.npz').exists() and (folder/'cache-receipt.json').exists(), 'Ambiguous started pass: never repeat inference'
            assert (folder/'control.json').exists(), 'Missing process runtime receipt; audit before continuing pending models'
            prior_control = json.loads((folder/'control.json').read_text())
            assert prior_control['status'] == 'complete' and prior_control['returncode'] == 0 and prior_control['termination_reason'] is None, 'Unclean prior pass; cache-only recovery until inspected'
            receipt = json.loads((folder/'cache-receipt.json').read_text())
            assert receipt['sha256'] == sha(folder/'predictions.npz') and not receipt['synthetic']
            continue
        remaining = manifest['aggregate_seconds'] - prior - (time.monotonic()-start)
        assert remaining > 30, 'Final assessment budget exhausted; preserve partial work'
        folder.mkdir()
        atomic_json(folder/'pass-started.json', {'name': model['name'], 'manifest_sha256': sha(assessment/'manifest.json'), 'started_at': datetime.now().astimezone().isoformat()})
        command = [sys.executable,'-B',__file__,'_worker','--assessment',str(assessment),'--name',model['name']]
        control = supervise_pass(command, folder, min(manifest['model_seconds'], remaining))
        assert control['status'] == 'complete' and control['termination_reason'] is None, 'Final pass failed; no automatic retry'
    report(assessment, qa)


def metrics(probability, labels):
    import numpy as np
    predicted = probability.argmax(axis=1)
    correct = int(np.sum(predicted == labels));n = len(labels);p = correct/n;z = 1.959963984540054
    denominator = 1+z*z/n;center = (p+z*z/(2*n))/denominator
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    confusion = np.zeros((2,2), dtype=int);np.add.at(confusion, (labels,predicted), 1)
    return {'correct': correct, 'count': n, 'accuracy': p, 'wilson95': [center-half,center+half],
            'cross_entropy': float(np.mean(-np.log(np.clip(probability[np.arange(n),labels],1e-7,1)))),
            'class_recall': (np.diag(confusion)/confusion.sum(axis=1)).tolist(),
            'confusion_matrix': confusion.tolist()}


def report(assessment, qa):
    import numpy as np
    manifest = load_manifest(assessment, qa, verify_models=False)
    models, correct_vectors, cache_hashes, missing = [], {}, {}, []
    labels = None
    for model in manifest['models']:
        folder = assessment/model['name'];cache = folder/'predictions.npz'
        if not cache.exists():
            missing.append(model['name']);continue
        receipt = json.loads((folder/'cache-receipt.json').read_text())
        assert sha(cache) == receipt['sha256'] and receipt['model_sha256'] == model['checkpoint_sha256'] and not receipt['synthetic']
        saved = np.load(cache);truth = saved['labels'];probability = saved['probabilities']
        np.testing.assert_array_equal(saved['original_row'], np.arange(manifest['count']))
        assert truth.shape == (manifest['count'],) and set(truth.tolist()) == {0,1}
        assert probability.shape == (manifest['count'],2) and np.isfinite(probability).all()
        assert ((probability >= 0) & (probability <= 1)).all()
        np.testing.assert_allclose(probability.sum(axis=1),1,atol=1e-6)
        if labels is not None:np.testing.assert_array_equal(labels,truth)
        labels = truth
        row = metrics(probability, labels);row.update(name=model['name'],run_status=model['run_status'])
        models.append(row);correct_vectors[model['name']] = probability.argmax(1) == labels
        cache_hashes[model['name']] = sha(cache)
    assert labels is not None, 'No verified cache to report'
    majority_probability = np.zeros((len(labels),2),dtype='float32');majority_probability[:,manifest['majority_class_from_TRAIN']] = 1
    majority = metrics(majority_probability,labels);majority.pop('cross_entropy');majority.update(name='TRAIN majority',run_status='reference');models.append(majority)
    contrasts = []
    for first, second in manifest['contrasts']:
        if first not in correct_vectors or second not in correct_vectors:continue
        a,b = correct_vectors[first],correct_vectors[second]
        contrasts.append({'contrast': first+'−'+second, 'accuracy_difference_pp': float(100*(a.mean()-b.mean())),
                          'first_correct_second_wrong': int(np.sum(a & ~b)), 'first_wrong_second_correct': int(np.sum(~a & b))})
    result = {'complete': not missing and not manifest['missing'], 'qa': qa, 'count': len(labels), 'candidate': manifest['candidate'],
              'candidate_rule': manifest['candidate_rule'], 'models': models, 'contrasts': contrasts,
              'missing_caches': missing, 'missing_checkpoints': manifest['missing'], 'cache_sha256': cache_hashes,
              'manifest_sha256': sha(assessment/'manifest.json'), 'no_retuning': True, 'uncertainty': manifest['uncertainty']}
    # Metrics JSON may survive a later Markdown export error; caches remain authoritative.
    atomic_json(assessment/'metrics.json',result)
    lines = ['# FordA frozen final assessment' + (' — synthetic QA' if qa else ''), '',
             f"Development-selected candidate: **{manifest['candidate']}**. All available frozen outcomes are retained; TEST does not select a replacement. Assessment complete: {result['complete']}.", '',
             '| Model | Training status | Correct / count | Accuracy | 95% Wilson interval | CE |', '|---|---|---:|---:|---|---:|']
    for row in models:
        interval = row['wilson95'];loss = f"{row['cross_entropy']:.6f}" if 'cross_entropy' in row else '—'
        lines.append(f"| {row['name']} | {row['run_status']} | {row['correct']} / {row['count']} | {row['accuracy']:.4%} | {interval[0]:.2%}–{interval[1]:.2%} | {loss} |")
    lines += ['', 'Intervals condition on a fixed trained model and independent test rows. They do not capture training-seed variability. Single-seed contrasts remain descriptive; no final-score retuning or architecture-level significance claim follows.', '',
              '[Metrics, class recalls, labelled confusion matrices and paired disagreement counts](metrics.json) · [Immutable pre-TEST manifest](manifest.json)', '',
              'Full-precision probability caches precede metric export. Missing or ambiguous started passes remain partial; cache-only reporting does not invoke a model.']
    (assessment/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze','preflight','evaluate','report','_worker'])
    parser.add_argument('--study',type=Path);parser.add_argument('--baseline',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--assessment',type=Path)
    parser.add_argument('--qa',action='store_true');parser.add_argument('--continue-pending',action='store_true')
    parser.add_argument('--name',choices=ARMS+['original']);parser.add_argument('--synthetic',action='store_true')
    args = parser.parse_args()
    if args.action == '_worker':
        worker(args.assessment.resolve(),args.name,args.synthetic);return
    def stop_between_passes(signum, frame):
        raise KeyboardInterrupt('Assessment interrupted between model passes; preserve all evidence')
    signal.signal(signal.SIGTERM, stop_between_passes)
    signal.signal(signal.SIGINT, stop_between_passes)
    # Retained for the full operation; no evaluation or preflight while a trainer owns either slot.
    locks = []
    for name in ['forda-study-training.lock','forda-pooling-training.lock','forda-final-evaluation.lock']:
        lock = (ROOT/'outputs'/name).open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('A trainer/evaluator owns the compute slot')
        locks.append(lock)
    if args.action == 'freeze':
        if not args.study or not args.output:parser.error('Freeze needs --study and --output')
        if args.baseline and not args.qa:parser.error('Baseline override is QA-only')
        freeze(args.study.resolve(),(args.baseline or ROOT/'outputs/forda-full-20261014').resolve(),args.output.resolve(),args.qa)
    else:
        if not args.assessment:parser.error('Provide --assessment')
        assessment = args.assessment.resolve()
        assert assessment.is_relative_to(ROOT/'outputs'), 'Use a project output directory'
        if args.action == 'preflight':preflight(assessment,args.qa)
        elif args.action == 'evaluate':evaluate(assessment,args.qa,args.continue_pending)
        else:report(assessment,args.qa)


if __name__ == '__main__':main()
