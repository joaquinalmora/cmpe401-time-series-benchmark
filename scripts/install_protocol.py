"""Check/install an already verified protocol at the legacy FordA input path.

Copies opaque bytes only. Does not derive splits, import numerical libraries,
read raw datasets, train, score or resume a historical run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT/'outputs/protocol-20260926T181423583378Z'
FILES = ['protocol-data.npz', 'protocol.json', 'e2e-receipt.json']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def permitted(path):
    if 'Confidential' in path.parts or path.is_symlink():
        raise ValueError('Restricted/symlink input refused')
    path = path.resolve()
    if 'Confidential' in path.parts or not path.is_relative_to(ROOT/'outputs'):
        raise ValueError('Use this project outputs directory')
    return path


def install(source, output, check_only):
    source, output = permitted(source), permitted(output)
    if output.exists() or output == CANONICAL or output.is_relative_to(CANONICAL):
        raise ValueError('Use a fresh separate receipt output')
    if not check_only and (CANONICAL.exists() or CANONICAL.is_symlink()):
        raise ValueError('Canonical protocol already exists; preserve it and use --check-only')
    paths = [source/name for name in FILES]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('Three regular protocol evidence files required')
    expected_path = ROOT/'reports/evaluation-protocol-receipt.json'
    metadata_path = ROOT/'reports/evaluation-protocol-data.json'
    expected, receipt = read(expected_path), read(source/'e2e-receipt.json')
    if expected['passed'] is not True or receipt['passed'] is not True:
        raise ValueError('Passing retained and generated protocol QA required')
    if (sha(source/'protocol-data.npz') != expected['derivative_sha256'] or
            receipt['derivative_sha256'] != expected['derivative_sha256']):
        raise ValueError('Protocol bytes differ from the retained derivative SHA256')
    if read(source/'protocol.json') != read(metadata_path):
        raise ValueError('Protocol metadata differs from retained metadata')
    hashes = {path.name: sha(path) for path in paths}
    output.mkdir(parents=True, exist_ok=False)
    if not check_only:
        # Exclusive reservation: even an empty existing historical path is refused.
        CANONICAL.mkdir(exist_ok=False)
        for path in paths:
            shutil.copyfile(path, CANONICAL/path.name)
        if any(sha(CANONICAL/name) != value for name, value in hashes.items()):
            raise ValueError('Copy changed; retain the incomplete directory for diagnosis')
    if any(sha(source/name) != value for name, value in hashes.items()):
        raise ValueError('Source changed during installation')
    result = dict(status='verified', installed=not check_only, source=str(source),
                  canonical_directory=str(CANONICAL), file_sha256=hashes,
                  retained_receipt_sha256=sha(expected_path), retained_metadata_sha256=sha(metadata_path),
                  installer_sha256=sha(Path(__file__)), models_loaded=0, raw_data_read=False,
                  training=False, final_scoring=False,
                  scope='Opaque byte/metadata equality against retained evidence; not a rerun of semantic protocol QA')
    with (output/'receipt.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=CANONICAL)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(install(args.source, args.output, args.check_only), indent=2))
