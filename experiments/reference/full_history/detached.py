"""Detached lifetime-locked launcher for the history-only replay experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path('/data/rongyuan/lrp_model_editing')
HERE = Path(__file__).resolve().parent
REMOTE = Path('/data/rongyuan/lrp_model_editing/runs/qwen17_history_only_20261212')
TAG = 'QWEN17_RUN_ROOT'


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def contained(path, root=None):
    path, root = Path(path).resolve(), Path(HERE if root is None else root).resolve()
    if not path.is_relative_to(root):
        raise RuntimeError(f'Path outside approved run: {path}')
    return path


def atomic(path, value, *, root=None):
    path = contained(path, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=4, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == 'posix':
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def verify_files(root, files):
    if not isinstance(files, dict) or not files:
        raise RuntimeError('Empty frozen file manifest')
    for relative, expected in files.items():
        pure = PurePosixPath(relative)
        if pure.is_absolute() or '..' in pure.parts or '\\' in relative or ':' in relative:
            raise RuntimeError('Invalid frozen path')
        if sha(contained(Path(root) / relative, root)) != expected:
            raise RuntimeError(f'Frozen file changed: {relative}')


def assert_context():
    if os.name != 'posix' or Path.cwd().resolve() != ROOT or HERE.resolve() != REMOTE:
        raise RuntimeError('Run the deployed controller from /data/rongyuan/lrp_model_editing')


def readiness():
    value = load(HERE / 'readiness.json')
    required = {'experiment.py', 'controller.py', 'detached.py', 'run_env.sh',
                'editing.json', 'evolution.json', 'manifest.json', 'configure.py',
                'bootstrap_seed.py', 'data_protocol.json', 'prefix_import.json',
                'provenance/source_preservation.json', 'provenance/source_audit.json',
                'verified_implementation/status.json', 'verified_implementation/manifest.json',
                'verified_implementation/pytest.log', 'control/wall15min/case_wall_supervisor.py',
                'control/wall15min/test_case_wall_supervisor.py'}
    files = value.get('file_sha256', {})
    if (value.get('ready') is not True or not isinstance(files, dict)
            or not required <= files.keys()
            or not any(name.startswith('verified_implementation/code/') for name in files)):
        raise RuntimeError('A complete frozen readiness record with verified implementation is required')
    verify_files(HERE, value['file_sha256'])
    return sha(HERE / 'readiness.json')


def identity(pid):
    entry = Path('/proc') / str(pid)
    raw = (entry / 'stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    return dict(pid=int(pid), start_ticks=fields[19], state=fields[0], parent_pid=int(fields[1]),
                session_id=int(fields[3]), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def alive(record):
    if not record:
        return False
    if not {'pid', 'start_ticks', 'boot_id'} <= record.keys():
        raise RuntimeError('Incomplete process identity')
    try:
        current = identity(record['pid'])
    except (FileNotFoundError, ProcessLookupError):
        return False
    return (current['start_ticks'] == str(record['start_ticks']) and current['boot_id'] == record['boot_id']
            and current['state'] not in ('Z', 'X'))


def ancestors():
    result, pid = set(), os.getpid()
    while pid > 0 and pid not in result:
        result.add(pid)
        try:
            pid = identity(pid)['parent_pid']
        except (FileNotFoundError, ProcessLookupError):
            break
    return result


def live_processes(exclude=()):
    result = []
    needle = (TAG + '=' + str(HERE)).encode()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) in exclude:
            continue
        try:
            current = identity(int(entry.name))
            if current['state'] in ('Z', 'X'):
                continue
            command = (entry / 'cmdline').read_bytes()
            try:
                tagged = needle in (entry / 'environ').read_bytes().split(b'\0')
            except PermissionError:
                tagged = False
            if tagged or str(HERE).encode() in command or str(HERE.relative_to(ROOT)).encode() in command:
                result.append(current)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def ignore_hup():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


def deadline_environment(state, environment):
    return dict(environment, QWEN17_DEADLINE_EPOCH=str(state['deadline_epoch']))


def arm_deadline():
    deadline = float(os.environ['QWEN17_DEADLINE_EPOCH'])
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError('The original seven-day experiment deadline expired')
    def expired(signum, frame):
        raise TimeoutError('The original seven-day experiment deadline expired')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)


def spawn_detached(command, log_path, lock_fd, *, environment=None, cwd=ROOT, root=None):
    log_path = contained(log_path, root)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ignore_hup()
    with log_path.open('xb', buffering=0) as log:
        return subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
            pass_fds=(lock_fd,), env=environment)


def verify_lock(fd):
    import fcntl
    expected = HERE / 'control/lifetime.lock'
    if Path(os.readlink(f'/proc/self/fd/{fd}')).resolve() != expected:
        raise RuntimeError('Missing inherited lifetime lock')
    if os.fstat(fd).st_ino != expected.stat().st_ino:
        raise RuntimeError('Lifetime lock inode changed')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, True)


def new_state(previous, *, resume, attempt, epoch):
    if previous and not resume:
        raise RuntimeError('An earlier attempt exists; inspect and use explicit --resume')
    if resume and previous is None:
        raise RuntimeError('Resume requires an existing campaign state')
    if previous and previous.get('status') in ('complete', 'policy_stopped'):
        raise RuntimeError('Completed or intentionally stopped campaign cannot resume')
    deadline = previous['deadline_epoch'] if previous else epoch + 7 * 86400
    if epoch >= deadline:
        raise RuntimeError('The campaign seven-day deadline expired')
    return dict(schema_version=1, attempt_id=attempt, previous_attempt=(previous or {}).get('attempt_id'),
        resume=bool(resume), status='starting', started_at=now(), deadline_epoch=deadline,
        batch_count=374, full_training_plan_cases=379, training_batch_offset=5, epochs=1)


def attempt_dir(attempt):
    if re.fullmatch(r'[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-[0-9a-f]{8}', attempt or '') is None:
        raise RuntimeError('Invalid attempt ID')
    return contained(HERE / 'control/attempts' / attempt)


def launch(resume=False):
    if (HERE / 'phase_stop.json').exists():
        raise RuntimeError('Intentional policy stop prohibits automatic resume')
    if (HERE / 'control/wall15min/pause.json').exists():
        raise RuntimeError('Persistent supervisor pause prohibits launch')
    import fcntl
    assert_context()
    (HERE / 'control').mkdir(exist_ok=True)
    with (HERE / 'control/lifetime.lock').open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('A controller or descendant still holds the lifetime lock') from error
        if live_processes(exclude=ancestors()):
            raise RuntimeError('Experiment descendants still exist; refusing overlap')
        frozen = readiness()
        prior_path = HERE / 'control/launch_intent.json'
        previous = load(HERE / 'status.json') if (HERE / 'status.json').exists() else None
        if prior_path.exists():
            intent = load(prior_path)
            if previous is None or previous['attempt_id'] != intent['attempt_id']:
                previous = intent['state']
        if previous and previous['readiness_sha256'] != frozen:
            raise RuntimeError('Readiness changed between attempts')
        attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ-') + uuid.uuid4().hex[:8]
        state = new_state(previous, resume=resume, attempt=attempt, epoch=time.time())
        state['readiness_sha256'] = frozen
        directory = attempt_dir(attempt)
        directory.mkdir(parents=True)
        intent = {'attempt_id': attempt, 'state': state}
        atomic(prior_path, intent)
        atomic(directory / 'launch_intent.json', intent)
        atomic(HERE / 'status.json', state)
        command = [str(ROOT / '.venv-cuda/bin/python'), '-u', '-B', str(HERE / 'controller.py'),
                   '--attempt', attempt, '--lock-fd', str(handle.fileno())]
        child = spawn_detached(command, directory / 'controller.log', handle.fileno(),
            environment=dict(os.environ, **{TAG: str(HERE)}, PYTHONDONTWRITEBYTECODE='1'))
        result = dict(attempt_id=attempt, controller=identity(child.pid), detached=True,
                      log=str(directory / 'controller.log'), resume=resume)
        atomic(directory / 'launch.json', result)
        return result


def status():
    value = load(HERE / 'status.json') if (HERE / 'status.json').exists() else {'status': 'not_started'}
    value['observed_at'] = now()
    value['live_processes'] = live_processes(exclude=ancestors())
    value['controller_alive'] = alive(value.get('controller'))
    if value.get('status') in ('running', 'starting') and not value['controller_alive']:
        value['observation'] = 'descendants_alive' if value['live_processes'] else 'interrupted_requires_explicit_resume'
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'status'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    assert_context()
    print(json.dumps(launch(args.resume) if args.action == 'launch' else status(), indent=4))


if __name__ == '__main__':
    main()
