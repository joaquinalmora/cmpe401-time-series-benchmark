"""Bounded final weather evaluation; reuse the verified independent supervisor."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from run_weather import atomic_json, sha, supervise
ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'outputs/weather-experiments-20261003T034110177251Z'
PROTOCOL=ROOT/'outputs/protocol-20260926T181423583378Z'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['weather'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--qa',action='store_true')
    args=p.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):
        p.error('Use a fresh project output directory')
    receipt=json.loads((PROTOCOL/'e2e-receipt.json').read_text())
    assert receipt['passed'] and sha(PROTOCOL/'protocol-data.npz')==receipt['derivative_sha256']
    freeze=json.loads((SUITE/'selection-freeze.json').read_text())
    assert freeze['predeclared_final_comparisons']==['B0','C1','C2','C3','persistence']
    for row in freeze['runs']:
        folder=SUITE/row['variant']
        assert sha(folder/'config.json')==row['config_sha256']
        assert sha(folder/row['selected_checkpoint'])==row['selected_checkpoint_sha256']
        config=json.loads((folder/'config.json').read_text())
        assert config['protocol_data_sha256']==receipt['derivative_sha256']
        assert config['protocol_json_sha256']==sha(PROTOCOL/'protocol.json')
    config={'stage':args.stage,'qa':args.qa,'protocol':str(PROTOCOL),'suite':str(SUITE),
            'protocol_sha256':receipt['derivative_sha256'],'freeze_sha256':sha(SUITE/'selection-freeze.json'),
            'worker_sha256':sha(ROOT/'scripts/course_stage_worker.py'),'runner_sha256':sha(__file__),
            'supervisor_sha256':sha(ROOT/'scripts/run_weather.py')}
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'config.json',config)
    claim=SUITE/'final-evaluation-claim.json'
    if not args.qa:
        with claim.open('x') as f:
            json.dump({'started_at_utc':datetime.now(timezone.utc).isoformat(),'output':str(out),
                       'freeze_sha256':config['freeze_sha256'],'status':'started'},f,indent=2)
    result=supervise([sys.executable,'-B',str(ROOT/'scripts/course_stage_worker.py'),'--output',str(out)],out,300,3000)
    if not args.qa:
        state=json.loads(claim.read_text()); state['status']=result['status']; atomic_json(claim,state)
    print(json.dumps({'output':str(out),**result},indent=2))
    if result['status']!='complete':
        sys.exit(1)

if __name__=='__main__':
    main()
