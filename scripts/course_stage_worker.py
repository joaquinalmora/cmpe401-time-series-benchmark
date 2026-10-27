"""Local CPU evaluation using frozen weather models and prepared target splits."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
from run_weather import atomic_json, sha
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(KERAS_BACKEND='tensorflow',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',
    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',
    TF_ENABLE_ONEDNN_OPTS='0',TF_DETERMINISTIC_OPS='1',KERAS_HOME=str(ROOT/'data/keras-cache'))
STOP=False

def stop(signum,frame):
    global STOP
    STOP=True

signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)

def weather(config,out,keras,np):
    suite=Path(config['suite'])
    freeze=json.loads((suite/'selection-freeze.json').read_text())
    data=np.load(Path(config['protocol'])/'protocol-data.npz')
    split='validation' if config['qa'] else 'test'
    ids=data['weather_'+split]
    times=data['time_ns'][ids+12]
    assert np.all(times-data['time_ns'][ids]==12*3600*10**9)
    if not config['qa']:
        assert len(ids)==17121 and np.all(times>=np.datetime64('2015-01-01','ns').astype('int64'))
    features=((data['weather_features']-data['mean'])/data['std']).astype('float32')
    y=features[ids+12,1].astype('float64')
    persistence=features[ids,1].astype('float64')
    mean,std=float(data['mean'][1]),float(data['std'][1])
    def metrics(prediction):
        error=prediction.astype('float64')-y
        return {'mae_celsius':float(np.mean(np.abs(error))*std),
                'rmse_celsius':float(np.sqrt(np.mean(error**2))*std),
                'normalized_mse':float(np.mean(error**2))}
    result={'status':'incomplete','qa':config['qa'],'split':'development' if config['qa'] else 'final',
            'frozen_selected_variant':freeze['selected_variant'],'target_count':len(ids),
            'metrics':{'persistence':metrics(persistence)},'models_updated':False,'checkpoints_unchanged':True,
            'raw_validation_overlap_count':json.loads((suite/'verification.json').read_text())['raw_validation_overlap_with_cleaned_test_targets'],
            'limitation':'Raw-example validation overlaps cleaned final dates. Selection stays frozen; no retuning.',
            'official_test_scored':not config['qa'],'checkpoint_hashes':{}}
    monthly=[]
    for row in freeze['runs']:
        folder=suite/row['variant']; c=json.loads((folder/'config.json').read_text())
        checkpoint=folder/row['selected_checkpoint']
        model=keras.models.load_model(checkpoint,compile=False)
        predictions=[]
        for start in range(0,len(ids),256):
            if STOP:
                atomic_json(out/'result.json',result)
                return
            anchors=ids[start:start+256]
            x=features[anchors[:,None]+np.arange(-c['context']+1,1)]
            assert np.isfinite(x).all()
            predictions.append(model(x,training=False).numpy()[:,0])
        pred=np.concatenate(predictions)
        assert np.isfinite(pred).all()
        np.savez_compressed(out/(row['variant']+'-predictions.npz'),target_time_ns=times,
            target_celsius=y*std+mean,prediction_celsius=pred.astype('float64')*std+mean,
            persistence_celsius=persistence*std+mean)
        result['metrics'][row['variant']]=metrics(pred)
        assert sha(checkpoint)==row['selected_checkpoint_sha256']
        result['checkpoint_hashes'][row['variant']]=sha(checkpoint)
        months=times.astype('datetime64[ns]').astype('datetime64[M]')
        for month in np.unique(months):
            mask=months==month
            errors=(pred[mask].astype('float64')-y[mask])*std
            ref=(persistence[mask]-y[mask])*std
            monthly.append([row['variant'],str(month),int(mask.sum()),float(np.mean(abs(errors))),
                            float(np.sqrt(np.mean(errors**2))),float(np.mean(abs(ref)))])
        atomic_json(out/'result.json',result)
        print(json.dumps({'variant':row['variant'],'metrics':result['metrics'][row['variant']]}),flush=True)
        del model
        keras.backend.clear_session()
    with (out/'monthly-errors.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['variant','month','count','mae_celsius','rmse_celsius','persistence_mae_celsius']);writer.writerows(monthly)
    result['status']='complete'
    atomic_json(out/'result.json',result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    config=json.loads((args.output/'config.json').read_text())
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras
    import numpy as np
    keras.utils.set_random_seed(401)
    weather(config,args.output,keras,np)

if __name__=='__main__':
    main()
