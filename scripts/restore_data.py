"""Restore missing public assets from the retained audit; never rewrite that audit."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen
import zipfile

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'reports/data-audit.json'
ASSETS={'data/forda/FordA_TRAIN.tsv':40*1024**2,'data/forda/FordA_TEST.tsv':40*1024**2,'data/jena/jena_climate_2009_2016.csv.zip':40*1024**2,'data/jena/jena_climate_2009_2016.csv':80*1024**2}
CSV='data/jena/jena_climate_2009_2016.csv'
RESERVE=8*1024**3


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(path,row):
    if path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:raise ValueError(f'Pinned asset mismatch; existing bytes preserved: {row["path"]}')


def save(path,value):
    temporary=path.with_suffix('.json.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def install(partial,target,row):
    verify(partial,row)
    # A hard link creates a new target atomically without replacing existing bytes.
    try:os.link(partial,target)
    except FileExistsError:verify(target,row)
    partial.unlink()


def download(row):
    target=ROOT/row['path'];target.parent.mkdir(parents=True,exist_ok=True);partial=target.with_name(target.name+'.restore-partial')
    with partial.open('xb') as stream:
        with urlopen(row['url'],timeout=30) as response:
            count=0
            while chunk:=response.read(1024**2):
                count+=len(chunk)
                if count>row['bytes']:raise ValueError(f'Download exceeds pinned size: {row["path"]}')
                stream.write(chunk)
    install(partial,target,row)


def extract_csv(row):
    target=ROOT/CSV;archive=ROOT/(CSV+'.zip');partial=target.with_name(target.name+'.restore-partial')
    with zipfile.ZipFile(archive) as z:
        info=z.getinfo(target.name)
        if info.is_dir() or info.file_size!=row['bytes']:raise ValueError('Pinned Jena archive member size differs')
        with z.open(info) as source,partial.open('xb') as stream:
            count=0
            while chunk:=source.read(1024**2):
                count+=len(chunk)
                if count>row['bytes']:raise ValueError('Jena member exceeds pinned size')
                stream.write(chunk)
    install(partial,target,row)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True,help='Fresh restoration receipt directory under project outputs');parser.add_argument('--offline',action='store_true',help='Verify all retained files only; fail if anything is missing');args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out.exists():parser.error('Use a fresh project outputs directory')
    audit_bytes=AUDIT.read_bytes();audit=json.loads(audit_bytes);rows={r['path']:r for r in audit['files']}
    if len(rows)!=len(audit['files']) or rows.keys()!=ASSETS.keys():raise ValueError('Unexpected retained audit asset set')
    for name,row in rows.items():
        if not 0<row['bytes']<=ASSETS[name]:raise ValueError(f'Pinned size outside setup bound: {name}')
    out.mkdir(parents=True);receipt={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'audit_sha256':hashlib.sha256(audit_bytes).hexdigest(),'script_sha256':digest(Path(__file__)),'offline':args.offline,'official_test_scored':False,'models_loaded':0,'upstream_revision_lookup':False,'assets':[]};save(out/'receipt.json',receipt)
    try:
        missing=[]
        for name,row in rows.items():
            target=ROOT/name;partial=target.with_name(target.name+'.restore-partial')
            if partial.exists():raise ValueError(f'Interrupted restoration evidence exists; not retried: {partial.relative_to(ROOT)}')
            if target.exists():verify(target,row)
            else:missing.append(name)
        if args.offline and missing:raise FileNotFoundError('Offline verification cannot restore missing assets: '+', '.join(missing))
        if missing and shutil.disk_usage(ROOT).free<RESERVE+sum(rows[n]['bytes'] for n in missing):raise RuntimeError('Insufficient free space to preserve the existing 8 GiB setup reserve')
        for name in ASSETS:
            row=rows[name]
            if name in missing:
                if name==CSV:extract_csv(row);action='extracted named Jena member'
                else:download(row);action='downloaded pinned URL'
            else:action='verified cached asset'
            verify(ROOT/name,row);receipt['assets'].append({'path':name,'sha256':row['sha256'],'bytes':row['bytes'],'action':action});save(out/'receipt.json',receipt)
        if AUDIT.read_bytes()!=audit_bytes:raise ValueError('Retained audit changed during restoration')
        receipt.update(status='complete',historical_audit_unchanged=True,finished_at=datetime.now(timezone.utc).isoformat());save(out/'receipt.json',receipt)
    except Exception as error:
        receipt.update(status='failed',error_type=type(error).__name__,error=str(error),partial_evidence_preserved=True);save(out/'receipt.json',receipt);raise
    print(json.dumps({'status':'complete','receipt':str(out/'receipt.json'),'restored_assets':len(missing),'official_test_scored':False}))


if __name__=='__main__':main()
