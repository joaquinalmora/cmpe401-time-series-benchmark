"""Sequential source-bound study queue; normal window pauses resume, failures stop."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import psutil
from run_weather import atomic_json, sha
ROOT = Path(__file__).resolve().parents[1]
SHUTDOWN_RESERVE = 25


def owned_alive(identity):
    try:
        process = psutil.Process(identity['pid'])
        return (abs(process.create_time() - identity['created']) < .01
                and process.is_running() and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def capture_owned(child, folder, owned):
    """Retain identities before supervisor exit can reparent its detached worker."""
    supervisor = owned[child.pid]
    if owned_alive(supervisor):
        try:
            descendants = psutil.Process(child.pid).children(recursive=True)
            for process in descendants:
                try:
                    owned[process.pid] = {'pid': process.pid, 'created': process.create_time(),
                                          'pgid': os.getpgid(process.pid)}
                except (psutil.NoSuchProcess, ProcessLookupError):
                    pass  # A child ended between discovery and identity capture.
        except psutil.NoSuchProcess:
            pass
    receipt = folder / 'active-process.json'
    if receipt.exists():
        active = json.loads(receipt.read_text())
        if active['supervisor_pid'] == child.pid:
            worker = {'pid': active['worker_pid'], 'created': active['worker_create_time']}
            if owned_alive(worker):
                try:
                    worker['pgid'] = os.getpgid(worker['pid'])
                    owned[worker['pid']] = worker
                except ProcessLookupError:
                    pass


def signal_owned(owned, signum):
    groups = set()
    for identity in owned.values():
        if owned_alive(identity):
            try:
                if os.getpgid(identity['pid']) == identity['pgid']:
                    groups.add(identity['pgid'])
            except ProcessLookupError:
                pass
    for group in groups:
        try:
            os.killpg(group, signum)
        except ProcessLookupError:
            pass


def stop_owned(child, folder, owned, allowance):
    """Return clean only for graceful, verified termination within the remaining cap."""
    deadline = time.monotonic() + max(0, allowance)
    capture_owned(child, folder, owned)
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    # Reserve time for separately sessioned workers if the supervisor cannot clean up.
    graceful_until = deadline - min(2, allowance / 2)
    while time.monotonic() < graceful_until:
        capture_owned(child, folder, owned)
        child.poll()
        if not any(owned_alive(item) for item in owned.values()):
            return {'clean': True, 'forced': False, 'remaining_pids': []}
        time.sleep(min(.05, max(0, graceful_until - time.monotonic())))
    capture_owned(child, folder, owned)
    child.poll()
    remaining = [item for item in owned.values() if owned_alive(item)]
    forced = bool(remaining)
    if remaining:
        signal_owned(owned, signal.SIGTERM)
        soft_until = min(deadline - .2, time.monotonic() + .3)
        while time.monotonic() < soft_until:
            child.poll()
            if not any(owned_alive(item) for item in owned.values()):
                break
            time.sleep(.02)
        signal_owned(owned, signal.SIGKILL)
    while time.monotonic() < deadline:
        child.poll()
        if not any(owned_alive(item) for item in owned.values()):
            break
        time.sleep(.02)
    remaining = [item['pid'] for item in owned.values() if owned_alive(item)]
    return {'clean': not forced and not remaining, 'forced': forced, 'remaining_pids': remaining}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--runner', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    plan_hash = sha(args.plan)
    out = Path(plan['output_root']).resolve()
    if not out.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a project outputs directory')
    if args.qa != plan.get('qa', False):
        parser.error('QA identity mismatch')
    if args.runner and not args.qa:
        parser.error('Runner override is QA-only')
    runner = args.runner.resolve() if args.runner else ROOT / 'scripts/run_forda_study.py'
    if not args.qa:
        assert plan['status'] == 'frozen_after_timing_pilots'
        assert sha(runner) == plan['runner_sha256'] and sha(Path(__file__)) == plan['queue_sha256']
        assert 0 < plan['aggregate_seconds'] <= 14400
    lock = (out / 'queue.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another queue owns this study')
    state_path = out / 'queue-state.json'
    if state_path.exists():
        if not args.resume:
            parser.error('Existing queue evidence; explicit --resume required')
        previous = json.loads(state_path.read_text())
        if previous['plan_sha256'] != plan_hash:
            parser.error('Frozen plan changed; preserve the original queue identity')
        if previous['status'] != 'paused':
            parser.error('Only a clean paused queue can continue; inspect failures first')
        prior_wall = previous['accounted_wall_seconds']
    else:
        if args.resume:
            parser.error('No prior queue to resume')
        prior_wall = 0
    state = {'status': 'running', 'pid': os.getpid(), 'process_create_time': psutil.Process().create_time(),
             'started_at': datetime.now().astimezone().isoformat(), 'plan_sha256': plan_hash,
             'active_arm': None, 'accounted_wall_seconds': prior_wall, 'completed_arms': []}
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start = time.monotonic()

    def used():
        recorded = sum(json.loads((out / arm / 'control.json').read_text())['wall_seconds']
                       for arm in plan['arms'] if (out / arm / 'control.json').exists())
        return max(recorded, prior_wall + time.monotonic() - start)

    def save(status=None, reason=None):
        if status:
            state['status'] = status
        if reason:
            state['reason'] = reason
        state['accounted_wall_seconds'] = used()
        state['updated_at'] = datetime.now().astimezone().isoformat()
        atomic_json(state_path, state)
    save()
    for arm in plan['arms']:
        folder = out / arm
        if (folder / 'result.json').exists() and json.loads((folder / 'result.json').read_text())['status'] == 'complete':
            state['completed_arms'].append(arm)
            continue
        while True:
            if interrupted:
                save('paused', 'parent_signal')
                return
            if plan['aggregate_seconds'] - used() <= SHUTDOWN_RESERVE:
                save('budget_exhausted', 'aggregate_budget')
                raise SystemExit(1)
            if (folder / 'result.json').exists():
                prior = json.loads((folder / 'result.json').read_text())
                healthy = (prior['status'] == 'paused' and str(prior.get('reason', '')).startswith('session_window')
                           and prior.get('termination_reason') is None and prior.get('returncode') == 0)
                if not healthy:
                    save('failed', 'unsafe_resume_result')
                    raise SystemExit(1)
            command = [sys.executable, '-B', str(runner), '--plan', str(args.plan.resolve()),
                       '--output', str(folder), '--arm', arm, '--seconds', '1800']
            if args.qa:
                command += ['--qa']
            if folder.exists():
                command += ['--resume']
            state['active_arm'] = arm
            save()
            with (out / 'queue.log').open('a') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                created = psutil.Process(child.pid).create_time()
                owned = {child.pid: {'pid': child.pid, 'created': created, 'pgid': child.pid}}
                state['active_supervisor_pid'] = child.pid
                state['active_supervisor_create_time'] = created
                save()
                reason = None
                while child.poll() is None:
                    capture_owned(child, folder, owned)
                    if interrupted:
                        reason = 'parent_signal'
                    elif used() >= plan['aggregate_seconds'] - SHUTDOWN_RESERVE:
                        reason = 'aggregate_budget'
                    if reason:
                        grace = plan.get('qa_stop_grace_seconds', 23) if args.qa else 23
                        allowance = max(0, min(grace, plan['aggregate_seconds'] - used() - .2))
                        state['cleanup'] = stop_owned(child, folder, owned, allowance)
                        break
                    save()
                    time.sleep(.2)
                code = child.poll()
            if reason:
                if not state['cleanup']['clean']:
                    save('failed', 'forced_or_uncertain_cleanup')
                    raise SystemExit(1)
                if reason == 'parent_signal':
                    save('paused', reason)
                    return
                save('budget_exhausted', reason)
                raise SystemExit(1)
            if any(owned_alive(item) for item in owned.values()):
                allowance = max(0, min(5, plan['aggregate_seconds'] - used() - .2))
                state['cleanup'] = stop_owned(child, folder, owned, allowance)
                save('failed', 'worker_survived_supervisor')
                raise SystemExit(1)
            if code or not (folder / 'result.json').exists():
                save('failed', 'stage_failure')
                raise SystemExit(1)
            result = json.loads((folder / 'result.json').read_text())
            if result['status'] == 'complete':
                state['completed_arms'].append(arm)
                save()
                break
            healthy = (result['status'] == 'paused' and str(result.get('reason', '')).startswith('session_window')
                       and result.get('termination_reason') is None and result.get('returncode') == 0)
            if not healthy:
                save('failed', 'stage_not_healthy')
                raise SystemExit(1)
    state['active_arm'] = None
    save('complete')
    print(state_path)


if __name__ == '__main__':
    main()
