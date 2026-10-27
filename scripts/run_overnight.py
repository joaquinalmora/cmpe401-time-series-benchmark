"""Run the fixed local course queue sequentially, stopping at an absolute deadline."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import psutil
from run_weather import atomic_json, sha

STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def terminate_owned(process):
    try:
        parent = psutil.Process(process.pid)
        members = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for member in members:
        try:
            member.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(members, timeout=3)
    for member in alive:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=3)
    process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    deadline = datetime.fromisoformat(plan['deadline'])
    if deadline.tzinfo is None:
        p.error('Absolute deadline requires timezone')
    if deadline.timestamp() <= time.time():
        p.error('Deadline has passed')
    out = args.output.resolve()
    if out.exists():
        p.error('Use fresh queue evidence directory')
    out.mkdir(parents=True)
    atomic_json(out/'plan.json', plan)
    state = {'status': 'running', 'deadline': plan['deadline'], 'pid': os.getpid(),
        'plan_sha256': sha(out/'plan.json'), 'stages': [],
        'started': datetime.now(timezone.utc).isoformat()}
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def save():
        state['updated'] = datetime.now(timezone.utc).isoformat()
        atomic_json(out/'state.json', state)

    save()
    for stage in plan['stages']:
        if STOP or time.time() >= deadline.timestamp():
            state['status'] = 'interrupted' if STOP else 'stopped_at_deadline'
            break
        if deadline.timestamp() - time.time() < stage.get('minimum_remaining_seconds', 0):
            state.update(status='deferred_for_time', deferred_stage=stage['name'])
            break
        row = {'name': stage['name'], 'status': 'running',
            'started': datetime.now(timezone.utc).isoformat(),
            'result_file': stage.get('result_file')}
        state['stages'].append(row)
        with (out/(stage['name']+'.log')).open('w') as log:
            child = subprocess.Popen(stage['command'], cwd=stage['cwd'], stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            row['pid'] = child.pid
            save()
            while child.poll() is None:
                if STOP or time.time() >= deadline.timestamp():
                    terminate_owned(child)
                    state['status'] = 'interrupted' if STOP else 'stopped_at_deadline'
                    row['status'] = state['status']
                    break
                save()
                time.sleep(min(1, max(.01, deadline.timestamp()-time.time())))
        row.update(returncode=child.wait(), finished=datetime.now(timezone.utc).isoformat())
        if row['status'] == 'running':
            row['status'] = 'complete' if row['returncode'] == 0 else 'failed'
            if row.get('result_file') and Path(row['result_file']).is_file():
                receipt = json.loads(Path(row['result_file']).read_text())
                row['receipt_status'] = receipt['status']
                if receipt['status'] != 'complete':
                    row['status'] = 'incomplete'
            elif row.get('result_file'):
                row['status'] = 'failed'
        save()
        if row['status'] != 'complete':
            if state['status'] == 'running':
                state['status'] = row['status']
            break
    else:
        state['status'] = 'complete'
    state['finished'] = datetime.now(timezone.utc).isoformat()
    save()
    lines = ['# Overnight experiment queue', '', f"Status: **{state['status']}**", '',
             f"Deadline: {plan['deadline']}", '', '| Stage | Status | Evidence |', '| --- | --- | --- |']
    for row in state['stages']:
        evidence = row.get('result_file')
        link = f'[receipt]({evidence})' if evidence else 'orchestration check'
        lines.append(f"| {row['name']} | {row['status']} | {link} |")
    lines += ['', 'Full model claims require the completed run receipts and analysis. Partial runs remain incomplete.',
              'Official FordA TEST and VisDrone test-dev were not scored by this queue.', '']
    (out/'summary.md').write_text('\n'.join(lines))
    print(json.dumps(state, indent=2))
    if state['status'] != 'complete':
        sys.exit(1)


if __name__ == '__main__':
    main()
