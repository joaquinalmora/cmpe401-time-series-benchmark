"""Data-only transfer E2E before new-period scoring.
Failures: hourly averaging/offset shift, future normalization, wrong horizon,
short-context eligibility mismatch, sentinel imputation, duplicate-last,
seasonal baseline shifted by12h, nextyear endpoints included.
"""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
from pathlib import Path
import importlib.util,json,tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'scripts/prepare_weather_transfer.py'
assert SCRIPT.exists(),'Missing prospective weather preparation'
spec=importlib.util.spec_from_file_location('transfer_prepare',SCRIPT);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
t=pd.date_range('2025-01-01 00:10',periods=52560,freq='10min');cols=module.COLUMNS
f=pd.DataFrame({c:np.arange(len(t),dtype=float)+i for i,c in enumerate(cols)},index=t)
mean=np.arange(7,dtype=float);std=np.arange(1,8,dtype=float)
a=module.make_data(f,mean,std);assert len(a['anchors'])==8581 and len(a['time_ns'])==8760
assert str(np.datetime64(int(a['target_time_ns'][0]),'ns'))=='2025-01-08T11:10:00.000000000'
assert str(np.datetime64(int(a['target_time_ns'][-1]),'ns'))=='2025-12-31T23:10:00.000000000'
assert np.all(a['target_time_ns']-a['time_ns'][a['anchors']]==12*3600*10**9)
assert np.all(a['target_time_ns']-a['time_ns'][a['anchors']-12]==24*3600*10**9)
np.testing.assert_array_equal(a['mean'],mean);np.testing.assert_array_equal(a['std'],std)
np.testing.assert_allclose(a['features'][0],(f.iloc[0].to_numpy()-mean)/std)
changed=f.copy();changed.loc['2025-06-01 12:10',cols[0]]=-9999
b=module.make_data(changed,mean,std);assert len(b['anchors'])==8581-168
np.testing.assert_array_equal(b['mean'],mean)
duplicate=pd.concat([f,f.iloc[:1]*999]);c=module.make_data(duplicate,mean,std);np.testing.assert_array_equal(c['features'],a['features'])
with tempfile.TemporaryDirectory(prefix='cmpe401-weather-prepare-') as temp:
 p=Path(temp)/'prepared.npz';np.savez_compressed(p,**a);loaded=np.load(p)
 for k in a:np.testing.assert_array_equal(loaded[k],a[k])
receipt=ROOT/'reports/weather-transfer-prepare-e2e.json';receipt.write_text(json.dumps({'passed':True,'no_model_execution':True,'checks':['full2025 :10 instantaneous samples','8581 exact common168-context targets','origin+12h and seasonal target-24h','fixed external means/stds','single sentinel removes168input windows','first duplicate retained','nextyear timestamp excluded','saved derivative reload identical']},indent=2)+'\n');print(receipt)
