"""Preserve a completed raw export and derive corrected dates without retraining."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    assert run.is_relative_to(ROOT/'outputs')
    import numpy as np
    import pandas as pd
    config = json.loads((run/'config.json').read_text())
    result = json.loads((run/'result.json').read_text())
    assert config['variant'] == 'raw' and result['status'] == 'complete'
    source = ROOT/'data/jena/jena_climate_2009_2016.csv'
    assert sha(source) == config['raw_sha256']
    raw = pd.read_csv(source)
    split = int(.715*len(raw))
    count = len(raw)-split-792-714
    if config['sample_limit']:
        count = min(count, config['sample_limit'])
    target_rows = split+792+np.arange(count)
    correct = pd.to_datetime(raw['Date Time'].iloc[target_rows], format='%d.%m.%Y %H:%M:%S').to_numpy(dtype='datetime64[ns]').astype('int64')
    original = run/'development-predictions.npz'
    original_sha = sha(original)
    arrays = dict(np.load(original))
    assert len(correct) == result['development_examples']
    np.testing.assert_array_equal(arrays['target_time_ns'], correct//1000)
    np.testing.assert_allclose(arrays['target_celsius'], raw['T (degC)'].iloc[target_rows], rtol=0, atol=1e-5)
    arrays['target_time_ns'] = correct
    target = run/'development-predictions-time-corrected.npz'
    assert not target.exists()
    np.savez_compressed(target, **arrays)
    derivative = np.load(target)
    original_arrays = np.load(original)
    for name in original_arrays.files:
        if name != 'target_time_ns':
            np.testing.assert_array_equal(original_arrays[name], derivative[name])
    assert sha(original) == original_sha
    receipt = {'original_predictions_sha256': original_sha,
               'corrected_predictions_file': target.name, 'corrected_predictions_sha256': sha(target),
               'raw_csv_sha256': sha(source), 'target_count': count,
               'correction': 'original microseconds mislabeled ns; explicit source datetime64[ns]',
               'all_non_timestamp_arrays_identical': True, 'original_bytes_preserved': True,
               'scores_and_model_weights_unchanged': True}
    (run/'timestamp-correction.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
