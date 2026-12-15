"""One fresh repair worker, finite deadline, durable exit evidence; no automatic restart."""
import argparse
import os
import shlex
import shutil
import signal
import subprocess
import time
import detached as d


def wait_for_supervisor(state, *, limit_seconds=60):
    """Model work waits for the separately detached900s wall supervisor."""
    until=min(time.monotonic()+limit_seconds,time.monotonic()+state['deadline_epoch']-time.time())
    control=d.HERE/'control/wall15min'
    while time.monotonic()<until:
        if (d.HERE/'phase_stop.json').exists() or (control/'pause.json').exists():
            raise RuntimeError('Pause prevents worker startup')
        if (control/'status.json').exists() and (control/'launch.json').exists():
            wall=d.load(control/'status.json'); launch=d.load(control/'launch.json')
            if wall.get('status') in ('attention','paused','policy_stopped','complete'):
                raise RuntimeError('Wall supervisor is stopped')
            if wall.get('status') in ('armed','arming','watching','recovering') and d.alive(launch.get('supervisor')):
                policy=d.load(control/'policy.json')
                if policy.get('deadline_epoch')!=state['deadline_epoch'] or policy.get('original_readiness_sha256')!=state['readiness_sha256']:
                    raise RuntimeError('Supervisor policy differs from controller')
                return
        time.sleep(0.2)
    raise RuntimeError('No verified live wall supervisor; model worker was not started')


def save(state, directory):
    state['updated_at'] = d.now()
    d.atomic(directory / 'state.json', state)
    d.atomic(d.HERE / 'status.json', state)


def run(attempt, lock_fd):
    d.assert_context()
    d.verify_lock(lock_fd)
    d.ignore_hup()
    directory = d.attempt_dir(attempt)
    state = d.load(directory / 'launch_intent.json')['state']
    state.update(controller=d.identity(os.getpid()), status='running', phase='startup')
    save(state, directory)
    child, code, error = None, None, None
    try:
        if d.readiness() != state['readiness_sha256']:
            raise RuntimeError('Readiness changed after launch')
        wait_for_supervisor(state)
        args = [str(d.ROOT / '.venv-cuda/bin/python'), '-u', '-B', str(d.HERE / 'experiment.py'), 'run']
        if state['resume']:
            args.append('--resume')
        shell = 'set -e; trap "" HUP; source ' + shlex.quote(str(d.HERE / 'run_env.sh'))
        shell += '; exec ' + shlex.join(args)
        state.update(phase='experiment', worker_log=str(directory / 'experiment.log'))
        save(state, directory)
        child = d.spawn_detached(['bash', '--noprofile', '--norc', '-c', shell],
            directory / 'experiment.log', lock_fd,
            environment=d.deadline_environment(state,
                dict(os.environ, **{d.TAG: str(d.HERE)}, PYTHONDONTWRITEBYTECODE='1')))
        state['worker'] = d.identity(child.pid)
        save(state, directory)
        while child.poll() is None:
            remaining = state['deadline_epoch'] - time.time()
            if remaining <= 0:
                raise TimeoutError('The original seven-day experiment deadline expired')
            try:
                code = child.wait(timeout=min(30, remaining))
            except subprocess.TimeoutExpired:
                state['heartbeat_at'] = d.now()
                state['disk_free_bytes'] = shutil.disk_usage(d.HERE).free
                save(state, directory)
        code = child.returncode
        if code:
            raise RuntimeError(f'Experiment exited {code}; inspect experiment.log')
        from experiment import validate_completion
        proof = validate_completion()
        if proof.get('complete') is not True or proof.get('iterations') != 374 or proof.get('epochs') != 1:
            raise RuntimeError('Completion must verify all374 replay transactions')
        state.update(status='complete', phase='complete', completion=proof)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        state.update(status='failed', reason=error,
            recovery='Inspect logs and ensure every descendant exited, then use detached.py launch --resume')
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=30)
        code = child.returncode if child is not None else code
        state['ended_at'] = d.now()
        d.atomic(directory / 'exit.json', dict(exit_code=code, error=error,
            completion_verified=state['status'] == 'complete', ended_at=state['ended_at']))
        save(state, directory)
    return 0 if state['status'] in ('complete','policy_stopped') else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--lock-fd', type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.attempt, args.lock_fd))
