"""Retained exact preparation operation; fresh dated data directory required, TEST never extracted."""
from pathlib import Path
import urllib.request,hashlib,json,zipfile,shutil,time
R=Path(__file__).resolve().parents[1];D=R/'data/external-panel-20261018';assert not D.exists();D.mkdir()
assert shutil.disk_usage(D).free>8*1024**3
rows=[]
for name in ['FordB','Wafer','ECG200']:
 u=f'https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip';target=D/(name+'.zip');t=time.monotonic()
 with urllib.request.urlopen(u,timeout=40) as response,target.with_suffix('.partial').open('xb') as stream:
  total=0
  while b:=response.read(1024**2):
   total+=len(b);assert total<=64*1024**2 and time.monotonic()-t<120;stream.write(b)
 target.with_suffix('.partial').rename(target)
 with zipfile.ZipFile(target) as z:
  members=[i.filename for i in z.infolist() if '_TRAIN.' in i.filename.upper() and i.filename.lower().endswith(('.ts','.txt','.tsv'))]
  print(name,total,members,flush=True)
  # Materialize only explicitly named TRAIN. TEST members remain unopened in ZIP.
  chosen=next((s for s in members if s.lower().endswith('.tsv')),next((s for s in members if s.lower().endswith('.txt')),members[0]));info=z.getinfo(chosen);assert info.file_size<64*1024**2
  path=D/(name+'_TRAIN'+Path(chosen).suffix);path.write_bytes(z.read(chosen))
 rows.append({'dataset':name,'url':u,'archive':str(target),'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'train_member':chosen,'train_path':str(path),'train_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'test_extracted_or_read':False})
(D/'source-manifest.json').write_text(json.dumps({'official_sources':rows,'test_values_read':False},indent=2)+'\n')
