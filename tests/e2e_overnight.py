"""Exercise sequencing and failure stops without running training models."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
runner = ROOT/'scripts/run_overnight.py'
assert runner.is_file(), 'Missing bounded overnight orchestrator'
with tempfile.TemporaryDirectory(prefix='cmpe401-overnight-qa-') as tmp:
    base = Path(tmp)
    events = base/'events.jsonl'
    command = ('import json,time; from pathlib import Path; p=Path(%r); '
               'f=p.open("a"); f.write(json.dumps({"event":"start","name":%r})+"\\n"); f.flush(); '
               'time.sleep(.1); f.write(json.dumps({"event":"end","name":%r})+"\\n"); f.close()')
    stages = []
    for name in ('one', 'two'):
        stages.append({'name': name, 'cwd': str(base), 'command': [sys.executable, '-c', command % (str(events), name, name)]})
    plan = {'deadline': (datetime.now(timezone.utc)+timedelta(seconds=10)).isoformat(), 'stages': stages}
    (base/'plan.json').write_text(json.dumps(plan))
    subprocess.run([sys.executable, str(runner), '--plan', str(base/'plan.json'), '--output', str(base/'normal')], check=True, timeout=15)
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    assert [(r['event'],r['name']) for r in rows] == [('start','one'),('end','one'),('start','two'),('end','two')]
    state = json.loads((base/'normal/state.json').read_text())
    assert state['status'] == 'complete' and len(state['stages']) == 2
    plan['stages'][0]['command'] = [sys.executable, '-c', 'raise SystemExit(7)']
    (base/'plan.json').write_text(json.dumps(plan))
    failed = subprocess.run([sys.executable, str(runner), '--plan', str(base/'plan.json'), '--output', str(base/'failed')], timeout=15)
    assert failed.returncode != 0
    state = json.loads((base/'failed/state.json').read_text())
    assert state['status'] == 'failed' and len(state['stages']) == 1
    plan['deadline'] = (datetime.now(timezone.utc)+timedelta(seconds=1)).isoformat()
    plan['stages'][0]['command'] = [sys.executable, '-c', 'import time; time.sleep(30)']
    (base/'plan.json').write_text(json.dumps(plan))
    stopped = subprocess.run([sys.executable, str(runner), '--plan', str(base/'plan.json'), '--output', str(base/'deadline')], timeout=10)
    state = json.loads((base/'deadline/state.json').read_text())
    assert state['status'] == 'stopped_at_deadline' and len(state['stages']) == 1
    assert stopped.returncode != 0
    receipt = {'passed': True, 'checks': ['stages run sequentially', 'failure prevents subsequent stage', 'absolute deadline terminates owned stage', 'state records each outcome']}
    destination = ROOT/'reports/overnight-orchestration-e2e.json'
    destination.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))
