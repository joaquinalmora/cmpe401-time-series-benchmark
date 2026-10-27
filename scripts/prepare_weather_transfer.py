"""Freeze 2025 weather inputs/targets with historical normalization; no model work."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
COLUMNS=['p (mbar)','T (degC)','VPmax (mbar)','VPdef (mbar)','sh (g/kg)','rho (g/m**3)','wv (m/s)']
PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z'
SUITE=ROOT/'outputs/weather-experiments-20261003T034110177251Z'
RAW=ROOT/'data/weather-transfer-2025-20261015'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_data(frame,mean,std):
    if frame.index.tz is not None:raise ValueError('Keep documented naive MEZ timestamps')
    if list(frame.columns)!=COLUMNS or np.shape(mean)!=(7,) or np.shape(std)!=(7,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):raise ValueError('Historical feature/normalization mismatch')
    frame=frame.loc[~frame.index.duplicated(keep='first')].sort_index().replace(-9999,np.nan)
    grid=pd.date_range('2025-01-01 00:10','2025-12-31 23:10',freq='h');raw=frame.reindex(grid).to_numpy(dtype=np.float64);times=grid.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    anchors=np.arange(167,len(raw)-12);bad=~np.isfinite(raw).all(1);prefix=np.r_[0,np.cumsum(bad)];good=(prefix[anchors+1]-prefix[anchors-167]==0)&np.isfinite(raw[anchors+12,1]);anchors=anchors[good]
    targets=times[anchors+12];assert np.all(targets-times[anchors]==12*3600*10**9)
    assert np.all(targets-times[anchors-12]==24*3600*10**9)
    return {'weather_features':raw,'features':((raw-mean)/std).astype(np.float32),'time_ns':times,'anchors':anchors,'target_time_ns':targets,'target_temperature':raw[anchors+12,1],'mean':np.asarray(mean),'std':np.asarray(std)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();assert out.is_relative_to(ROOT/'outputs') and not out.exists(),'Use a fresh project output'
    audit=json.loads((RAW/'source-audit.json').read_text());assert sha(RAW/'mpi_roof_2025.csv')==audit['csv_sha256'] and sha(RAW/'mpi_roof_2025.zip')==audit['archive_sha256']
    assert audit['selected_features']==COLUMNS and audit['non600second_steps']==0 and audit['duplicate_timestamps']==0
    assert sha(PROTOCOL/'protocol-data.npz')=='b842b7d8eb51f40b8f1d16e3fae98d2bb54469e124350ff1c8ad059587e54fda'
    description=json.loads((PROTOCOL/'protocol.json').read_text());assert description['weather']['feature_names']==COLUMNS
    with np.load(PROTOCOL/'protocol-data.npz') as old:mean=old['mean'];std=old['std']
    np.testing.assert_array_equal(mean,description['weather']['normalization_mean']);np.testing.assert_array_equal(std,description['weather']['normalization_std'])
    raw=pd.read_csv(RAW/'mpi_roof_2025.csv',encoding='latin-1');frame=raw[COLUMNS].copy();frame.index=pd.DatetimeIndex(pd.to_datetime(raw['Date Time'],format='%d.%m.%Y %H:%M:%S'))
    data=make_data(frame,mean,std);assert len(data['anchors'])==8581,'Current audit had no missing values; unexpected eligibility needs audit'
    freeze=json.loads((SUITE/'selection-freeze.json').read_text());assert freeze['selected_variant']=='C1';models=[]
    for variant,context in [('C1',72),('B0',120)]:
        entry=next(r for r in freeze['runs'] if r['variant']==variant);checkpoint=SUITE/variant/entry['selected_checkpoint'];config=SUITE/variant/'config.json'
        assert sha(checkpoint)==entry['selected_checkpoint_sha256'] and sha(config)==entry['config_sha256'];assert json.loads(config.read_text())['context']==context
        models.append({'variant':variant,'context':context,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'config':str(config),'config_sha256':sha(config)})
    out.mkdir(parents=True);np.savez_compressed(out/'prepared-data.npz',**data)
    sources=[Path(__file__).resolve(),ROOT/'docs/weather-2025-transfer-plan.md',ROOT/'reports/weather-transfer-prepare-e2e.json',RAW/'source-audit.json',RAW/'mpi_roof_2025.zip',RAW/'mpi_roof_2025.csv',PROTOCOL/'protocol.json',PROTOCOL/'protocol-data.npz',SUITE/'selection-freeze.json']
    result={'scope':'Frozen2025same-station later-period assessment; no model run or forecast errors inspected','raw_csv_sha256':audit['csv_sha256'],'prepared_sha256':sha(out/'prepared-data.npz'),'target_time_sha256':hashlib.sha256(data['target_time_ns'].tobytes()).hexdigest(),'source_sha256':{str(f):sha(f) for f in sources},'features':COLUMNS,'models':models,'period':['2025-01-08 11:10','2025-12-31 23:10'],'target_count':len(data['anchors']),'hourly_count':len(data['time_ns']),'forecast_hours':12,'common_context':168,'normalization':'originalfinitehourly2009–2013means/std, unchanged','clock':'naive MEZ end-of-averaging-period, no DST conversion','raw2026midnight':'archive includes2026Jan100:00 interval end; :10grid never uses it','neural_refitting':False,'ridge_lags':[0,1,2,3,6,12,24,48,71],'ridge_alpha_grid':[1,10,100,1000],'ridge_selection':'TRAINfit,2014developmentMAE,smallestalphaontie; freezebefore2025prediction','bootstrap':{'replicates':2000,'calendar_block_days':14,'seed':419},'ridge_prepared':False,'assessment_executed':False}
    (out/'data-freeze.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'output':str(out),'target_count':result['target_count'],'prepared_sha256':result['prepared_sha256'],'target_time_sha256':result['target_time_sha256'],'models_verified':[m['variant'] for m in models]}))


if __name__=='__main__':main()
