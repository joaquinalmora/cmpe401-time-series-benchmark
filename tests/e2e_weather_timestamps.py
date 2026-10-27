"""Regression: raw reproduction exports actual nanosecond target timestamps."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT/'outputs'/('weather-timestamps-e2e-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
subprocess.run([sys.executable, '-B', str(ROOT/'scripts/run_weather.py'), '--protocol',
    str(ROOT/'outputs/protocol-20260926T181423583378Z'), '--output', str(out),
    '--variant', 'raw', '--seconds', '90', '--memory-mb', '1500', '--qa',
    '--sample-limit', '256', '--epochs', '1'], check=True, timeout=110)
raw = pd.read_csv(ROOT/'data/jena/jena_climate_2009_2016.csv')
split = int(.715*len(raw))
expected = pd.to_datetime(raw['Date Time'].iloc[split+792:split+792+256],
    format='%d.%m.%Y %H:%M:%S').to_numpy(dtype='datetime64[ns]').astype('int64')
predictions = np.load(out/'development-predictions.npz')
np.testing.assert_array_equal(predictions['target_time_ns'], expected,
    err_msg='Raw target timestamps are not actual nanoseconds')
result = json.loads((out/'result.json').read_text())
assert result['qa'] and result['status']=='complete'
receipt = {'passed':True,'output':str(out),'checks':['actual raw-window training',
    'target nanosecond timestamps equal source CSV dates','QA separate from research']}
(out/'timestamp-e2e-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
