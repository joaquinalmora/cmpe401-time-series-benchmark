"""Retained exact preparation operation; fresh dated data directory required, TEST never extracted."""
from pathlib import Path
import sys,json,hashlib,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));from run_external_panel import split,sha
D=R/'data/external-panel-20261018';sources=json.loads((D/'source-manifest.json').read_text());old=np.loadtxt(R/'data/forda/FordA_TRAIN.tsv',delimiter='\t')[:,1:].astype('float32');forda={hashlib.sha256(x.tobytes()).hexdigest() for x in old};audit=[]
for source,(name,n,length,seed) in zip(sources['official_sources'],[('FordB',3636,500,431),('Wafer',1000,152,432),('ECG200',100,96,433)],strict=True):
 assert source['dataset']==name and sha(source['train_path'])==source['train_sha256'];a=np.loadtxt(source['train_path']);assert a.shape==(n,length+1) and np.isfinite(a).all();classes=np.unique(a[:,0]);assert len(classes)==2;y=np.searchsorted(classes,a[:,0]);tr,dv=split(y,seed);x=a[:,1:].astype('float32');hashes=[hashlib.sha256(r.tobytes()).hexdigest() for r in x];cross=set(hashes[i] for i in tr)&set(hashes[i] for i in dv)
 target=D/(name+'_TRAIN.tsv');assert not target.exists();np.savetxt(target,a,delimiter='\t',fmt='%.18e');np.testing.assert_array_equal(np.loadtxt(target),a)
 row={**source,'canonical_train_path':str(target),'canonical_train_sha256':sha(target),'count':n,'length':length,'split_seed':seed,'classes':classes.tolist(),'class_counts':np.bincount(y).tolist(),'train_ids':tr.tolist(),'development_ids':dv.tolist(),'train_count':len(tr),'development_count':len(dv),'unique_feature_rows':len(set(hashes)),'duplicate_feature_values_crossing_split':len(cross),'feature_rows_shared_with_FordA_TRAIN':sum(h in forda for h in hashes),'eligible':not cross,'normalization':'none; supplied values consistently castfloat32','test_values_read':False}
 audit.append(row);print({k:v for k,v in row.items() if k not in ['train_ids','development_ids']},flush=True)
(D/'training-audit.json').write_text(json.dumps({'datasets':audit,'official_TEST_closed':True,'FordA_TRAIN_sha256':sha(R/'data/forda/FordA_TRAIN.tsv')},indent=2)+'\n')
