"""Relocated source-only restoration E2E, written before implementation.
Failures: retained audit prevents missing-data bootstrap; mutable upstream lookup;
wrong bytes installed; existing data overwritten; archive member mis-extracted;
audit rewritten; repeated cached run contacts network; interrupted partial retry.
"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
from tempfile import TemporaryDirectory
import hashlib,io,json,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'scripts/restore_data.py'
assert SCRIPT.exists(),'Missing pinned-audit dataset restoration command'
sha=lambda b:hashlib.sha256(b).hexdigest()
train=b'-1\t0.1\t0.2\n';test=b'1\t0.3\t0.4\n';weather=b'Date Time,T (degC)\n01.01.2009 00:10:00,1.0\n'
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('jena_climate_2009_2016.csv',weather);z.writestr('ignored-extra.txt',b'not extracted')
payloads={'/FordA_TRAIN.tsv':train,'/FordA_TEST.tsv':test,'/jena.zip':buf.getvalue()};requests=[]
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  requests.append(self.path)
  if self.path not in payloads:self.send_error(404);return
  body=payloads[self.path];self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
try:
 with TemporaryDirectory(prefix='cmpe401-pinned-data-e2e-') as folder:
  workspace=Path(folder);records=[]
  for path,url,body in [('data/forda/FordA_TRAIN.tsv','/FordA_TRAIN.tsv',train),('data/forda/FordA_TEST.tsv','/FordA_TEST.tsv',test),('data/jena/jena_climate_2009_2016.csv.zip','/jena.zip',payloads['/jena.zip']),('data/jena/jena_climate_2009_2016.csv','/jena.zip',weather)]:records.append({'path':path,'url':f'http://127.0.0.1:{server.server_port}'+url,'sha256':sha(body),'bytes':len(body)})
  audit={'files':records,'forda_source_revision':'a'*40,'source':'synthetic QA only'}
  def project(name):
   p=workspace/name;(p/'scripts').mkdir(parents=True);(p/'reports').mkdir();shutil.copy2(SCRIPT,p/'scripts/restore_data.py');(p/'reports/data-audit.json').write_text(json.dumps(audit));return p
  def run(p,name,offline=False):return subprocess.run([sys.executable,'-B',str(p/'scripts/restore_data.py'),'--output',str(p/'outputs'/name),*(['--offline'] if offline else [])],cwd=p,capture_output=True,text=True,timeout=30)
  p=project('relocated');original=(p/'reports/data-audit.json').read_bytes();r=run(p,'restored');assert r.returncode==0,r.stdout+r.stderr
  for row in records:assert sha((p/row['path']).read_bytes())==row['sha256']
  assert not list(p.rglob('ignored-extra.txt'));assert (p/'reports/data-audit.json').read_bytes()==original
  receipt=json.loads((p/'outputs/restored/receipt.json').read_text());assert receipt['status']=='complete' and receipt['official_test_scored'] is False
  assert requests==['/FordA_TRAIN.tsv','/FordA_TEST.tsv','/jena.zip'],requests
  before=len(requests);r=run(p,'verified',True);assert r.returncode==0,r.stdout+r.stderr;assert len(requests)==before
  corrupt=p/'data/forda/FordA_TRAIN.tsv';corrupt.write_bytes(b'existing bytes must survive');before=len(requests);r=run(p,'refused');assert r.returncode!=0;assert corrupt.read_bytes()==b'existing bytes must survive' and len(requests)==before
  assert (p/'reports/data-audit.json').read_bytes()==original
  q=project('missing-offline');before=len(requests);r=run(q,'offline',True);assert r.returncode!=0 and len(requests)==before
  q=project('remote-mismatch');old=payloads['/FordA_TRAIN.tsv'];payloads['/FordA_TRAIN.tsv']=b'wrong';r=run(q,'mismatch');assert r.returncode!=0;assert not (q/'data/forda/FordA_TRAIN.tsv').exists();payloads['/FordA_TRAIN.tsv']=old
  assert (q/'reports/data-audit.json').read_bytes()==original
  q=project('left-partial');partial=q/'data/forda/FordA_TRAIN.tsv.restore-partial';partial.parent.mkdir(parents=True);partial.write_bytes(b'interrupted evidence');before=len(requests);r=run(q,'partial');assert r.returncode!=0;assert partial.read_bytes()==b'interrupted evidence' and len(requests)==before
  outcome={'passed':True,'synthetic_only':True,'relocated_source_only_bootstrap':True,'pinned_URLs_and_hashes':True,'one_named_archive_member_only':True,'historical_audit_unchanged':True,'existing_corrupt_bytes_preserved':True,'wrong_download_not_installed':True,'cached_offline_verification_no_network':True,'missing_offline_refused':True,'interrupted_partial_not_retried':True,'models_loaded':0,'real_datasets_modified':False}
finally:server.shutdown();server.server_close();thread.join()
receipt=ROOT/'reports/data-restoration-e2e-20261016.json';receipt.write_text(json.dumps(outcome,indent=2)+'\n');print(receipt)
