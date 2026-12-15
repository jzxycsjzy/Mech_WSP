"""History-only, iteration-zero 900-second patch supervisor.

Deployed in RUN/control/wall15min.  All enforcement and recovery evidence is
sidecar data.  The original journal, configuration and repair budgets are read
only.  Automatic resume requires an authenticated stop and an unclosed budget.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

SOURCE = Path(__file__).resolve()
RUN = SOURCE.parent.parent.parent if SOURCE.parent.name == 'wall15min' else SOURCE.parent
_spec = importlib.util.spec_from_file_location('wall_original_detached', RUN / 'detached.py')
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)
COUNTERS = ('tool', 'forward', 'round', 'write')


def same_identity(left, right):
    return bool(left and right and all(str(left.get(k)) == str(right.get(k))
                for k in ('pid', 'start_ticks', 'boot_id'))
                and all(left.get(k) is not None for k in ('pid', 'start_ticks', 'boot_id')))


def epoch(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Naive journal timestamp')
    return parsed.timestamp()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def validate_policy(policy, root, readiness, deadline):
    expected = dict(schema='case-wall-policy/v1', wall_seconds=900, recovery_seconds=300,
                    term_grace_seconds=5, poll_seconds=0.2, drain_seconds=40,
                    run_root=str(root), original_readiness_sha256=readiness, deadline_epoch=deadline)
    if any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError('Wall policy identity, deadline, or fixed limits changed')
    if type(policy.get('first_iteration')) is not int or policy['first_iteration'] != 0:
        raise ValueError('Invalid policy first_iteration')
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError('Invalid original deadline')


class Journal:
    """Append-only reader; incomplete last writes are retried, corruption stops."""
    def __init__(self, path):
        self.path, self.offset, self.pending = Path(path), 0, b''
        self.rows, self.file_id = [], None

    def read(self):
        if not self.path.exists():
            if self.file_id is not None:
                raise ValueError('Original journal disappeared')
            return self.rows
        stat = self.path.stat()
        file_id = (stat.st_dev, stat.st_ino)
        if self.file_id is not None and (file_id != self.file_id or stat.st_size < self.offset):
            raise ValueError('Original journal replaced or truncated')
        self.file_id = file_id
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            added = stream.read()
            self.offset += len(added)
        pieces = (self.pending + added).split(b'\n')
        self.pending = pieces.pop()
        for line in pieces:
            row = json.loads(line)
            if row.get('sequence') != len(self.rows) + 1:
                raise ValueError('Original journal sequence is not contiguous')
            epoch(row['timestamp'])
            self.rows.append(row)
        return self.rows


def patch_windows(rows):
    windows, frozen, completions = {}, {}, {}
    for row in rows:
        p, kind = row.get('payload', {}), row['event_type']
        if kind == 'TrainingProtectionFrozen':
            frozen[p['iteration']] = p
        if kind == 'IterationCompleted':
            completions[p['iteration']] = row
        if kind != 'SessionStarted':
            continue
        logical = p.get('logical_operation_id', '')
        if p.get('stage') != 'proposal.patch' and not logical.endswith(':diagnose-patch'):
            continue
        if re.fullmatch(r'epoch1:iteration:[0-9]+:diagnose-patch', logical) is None:
            raise ValueError('Unexpected patch operation identity')
        iteration = int(logical.split(':')[2])
        if p.get('iteration') != iteration:
            raise ValueError('Patch iteration identity mismatch')
        window = windows.setdefault(logical, dict(logical_operation_id=logical, iteration=iteration,
            first_started_epoch=epoch(row['timestamp']), first_started_at=row['timestamp'], starts=[]))
        window['starts'].append(row)
    terminals = {row['operation_id']: row for row in rows
                 if row['event_type'] in ('SessionCompleted', 'SessionFailed')}
    for window in windows.values():
        window['latest'] = window['starts'][-1]
        window['terminal'] = terminals.get(window['latest']['operation_id'])
        window['frozen'] = frozen.get(window['iteration'])
        window['completion'] = completions.get(window['iteration'])
        window['late_terminal'] = next((term for start in window['starts']
            if (term := terminals.get(start['operation_id'])) is not None
            and epoch(term['timestamp']) > window['first_started_epoch'] + 900), None)
    return windows


def protection_snapshot(rows, through_sequence=None):
    """Read only the accepted incumbent/protection transitions relevant to a no-op.

    Core replay still validates every evaluation and acceptance prerequisite.
    This independent guard checks the protected seed evidence and ensures that
    timeout recovery neither changes the incumbent nor loses any protected ID.
    """
    incumbent, protected, seed, pin, repetitions = None, None, None, None, None
    declared, training_cases = None, None
    seed_confirmed, frozen, evaluations, historical_passes = False, {}, {}, set()
    for index, row in enumerate(rows, 1):
        if through_sequence is not None and row.get('sequence', index) > through_sequence:
            break
        kind, p = row['event_type'], row.get('payload', {})
        evaluation = p.get('evaluation', {})
        if (kind.startswith('Development')
                or (kind.startswith('Evaluation') and (
                    evaluation.get('split', p.get('split')) in ('development', 'dev')
                    or str(evaluation.get('purpose', p.get('purpose', ''))).startswith('development')))):
            raise ValueError('Development evaluation or gate is forbidden in history-only recovery')
        if kind == 'RunStarted':
            if seed is not None:
                raise ValueError('Duplicate RunStarted in protection history')
            seed = p.get('seed_candidate', {}).get('candidate_id')
            declared = p.get('initial_protected_case_ids')
            pin, repetitions = p.get('initial_protection_evaluation_id'), p.get('evaluation_repetitions')
            training_cases = p.get('training_case_ids')
            if (not isinstance(seed, str) or not seed or declared != ['2467', '2475', '3041', '3223']
                    or not isinstance(pin, str) or not pin or type(repetitions) is not int or repetitions < 1):
                raise ValueError('History-only replay requires the four declared seed cases and pinned evidence')
            if (p.get('history_only_acceptance') is not True
                    or type(p.get('training_protection_max_failures')) is not int
                    or p['training_protection_max_failures'] != 1
                    or p.get('protect_skipped_cases') is not True
                    or p.get('require_training_protection') is not True
                    or p.get('require_development_improvement', False) is not False
                    or p.get('training_protection_schema_version') != 'autosaddler-training-protection/v1'
                    or not isinstance(training_cases, list) or len(training_cases) != 379
                    or any(not isinstance(case, str) or not case for case in training_cases)
                    or len(set(training_cases)) != 379 or not set(declared) <= set(training_cases)):
                raise ValueError('History-only protection policy or 379-case training pool changed')
            incumbent, protected = seed, set(declared)
        elif kind == 'EvaluationCompleted':
            identity = evaluation.get('evaluation_id')
            if identity in evaluations and evaluations[identity] != evaluation:
                raise ValueError('Completed evaluation identity changed')
            evaluations[identity] = evaluation
            if pin is not None and identity == pin:
                require_pass_evidence(evaluation, seed, declared, repetitions, 'train_protection', 0)
                seed_confirmed = True
        elif kind == 'TrainingProtectionFrozen':
            targets, prior = p.get('target_case_ids'), p.get('protected_case_ids')
            if (not seed_confirmed or p.get('incumbent_candidate_id') != incumbent
                    or prior != sorted(protected) or not isinstance(targets, list) or len(targets) != 1
                    or any(not isinstance(case, str) or not case for case in targets)
                    or not set(targets) <= set(training_cases)):
                raise ValueError('Frozen transaction changed the accepted incumbent/protected set')
            frozen[p['iteration']] = p
        elif kind == 'HistoricalCasePassed':
            iteration = p.get('iteration')
            transaction = frozen.get(iteration)
            if (not seed_confirmed or transaction is None or iteration in historical_passes
                    or p.get('candidate_id') != incumbent
                    or transaction['incumbent_candidate_id'] != incumbent
                    or p.get('case_ids') != transaction['target_case_ids']):
                raise ValueError('Historical pass changed the frozen incumbent or target identity')
            proof = evaluations.get(p.get('evaluation_id'))
            if proof is None:
                raise ValueError('Historical pass lacks completed official evaluation evidence')
            require_pass_evidence(proof, incumbent, transaction['target_case_ids'], repetitions,
                                  'train_before', iteration)
            protected.update(transaction['target_case_ids'])
            historical_passes.add(iteration)
        elif kind == 'EvolutionRecorded' and p.get('accepted') is True:
            transaction = frozen.get(p.get('iteration'))
            candidate = p.get('candidate_id')
            if transaction is None or not isinstance(candidate, str) or not candidate:
                raise ValueError('Accepted evolution lacks frozen protection identity')
            protected.update(transaction['target_case_ids'])
            incumbent = candidate
        elif kind == 'IterationCompleted' and p.get('resulting_candidate_id') != incumbent:
            raise ValueError('Completed iteration differs from accepted incumbent')
    if not seed_confirmed or protected is None or not set(declared) <= protected:
        raise ValueError('Initial history is not established by pinned official evidence')
    return dict(incumbent_candidate_id=incumbent, protected_case_ids=sorted(protected),
                initial_protection_evaluation_id=pin)


def require_pass_evidence(evaluation, candidate, cases, repetitions, purpose, iteration):
    """Require a complete strict-pass observation grid for one official evaluation."""
    observations = evaluation.get('observations', [])
    expected = {(case, repetition) for case in cases for repetition in range(repetitions)}
    actual = {(observation.get('case_id'), observation.get('repetition')) for observation in observations}
    if (evaluation.get('candidate_id') != candidate or evaluation.get('purpose') != purpose
            or evaluation.get('split') != 'train' or evaluation.get('iteration') != iteration
            or evaluation.get('requested_case_ids') != cases or actual != expected
            or len(observations) != len(expected)
            or any(o.get('candidate_id') != candidate or o.get('split') != 'train'
                   or o.get('disposition') != 'success' or o.get('score') != 1.0 for o in observations)):
        raise ValueError('Historical strict-pass evidence is missing, failed, or mismatched')


def ownership(worker, observed, witnessed, excluded):
    """Identity-checked ancestry closure, retaining witnessed orphan descendants."""
    owned = {int(r['pid']): r for r in witnessed.values()
             if int(r['pid']) not in excluded and same_identity(r, observed.get(int(r['pid'])))}
    if worker and int(worker['pid']) not in excluded and same_identity(worker, observed.get(int(worker['pid']))):
        owned[int(worker['pid'])] = observed[int(worker['pid'])]
    changed = True
    while changed:
        changed = False
        for pid, row in observed.items():
            if pid not in owned and pid not in excluded and row.get('parent_pid') in owned:
                # The snapshot's parent still has its authenticated identity.
                owned[pid] = row
                changed = True
    return owned


def budget_path(root, window):
    frozen = window.get('frozen')
    if not frozen or frozen.get('iteration') != window['iteration']:
        raise ValueError('Missing frozen transaction identity')
    transaction = frozen.get('transaction_id')
    if transaction != f"epoch1:iteration:{window['iteration']}:repair":
        raise ValueError('Unexpected transaction identity')
    return root / 'results/epoch1/repair_transactions' / digest(transaction) / 'budget.json'


def load_budget(root, window):
    path = budget_path(root, window)
    budget = d.load(path)
    if (budget.get('schema') != 'repair-budget/v1'
            or budget.get('identity', {}).get('frozen') != window['frozen']
            or budget['identity'].get('transaction_id') != window['frozen']['transaction_id']):
        raise ValueError('Repair budget identity mismatch')
    for kind in COUNTERS:
        value = budget.get('spent', {}).get(kind)
        if type(value) is not int or value < 0:
            raise ValueError('Invalid repair budget counter')
        if sum(c['amount'] for c in budget.get('charges', []) if c['kind'] == kind) != value:
            raise ValueError('Repair charge ledger mismatch')
    cap, spent = budget['caps'].get('active_seconds'), budget['spent'].get('active_seconds')
    if cap != 7200 or type(spent) not in (int, float) or not math.isfinite(spent) or spent < 0:
        raise ValueError('Unexpected original active-time budget')
    return budget


def recovery_budget(root, window):
    if window.get('terminal') or window.get('completion'):
        raise ValueError('Expired patch already has terminal/result evidence')
    for start in window['starts']:
        session_id = start['payload']['session_id']
        if re.fullmatch(r'sha256:[0-9a-f]{64}', session_id) is None:
            raise ValueError('Invalid session identity')
        result = root / 'results/epoch1/sessions' / session_id[7:] / 'result.json'
        if result.exists():
            raise ValueError('Existing session result requires manual reconciliation')
    budget = load_budget(root, window)
    active = budget.get('active_attempt')
    if not active or active.get('id') != window['latest']['payload']['session_id']:
        raise ValueError('Recovery requires exact unclosed prior budget attempt')
    return budget


class System:
    def __init__(self):
        self.started_wall, self.started_monotonic = time.time(), time.monotonic()

    def time(self):
        return max(time.time(), self.started_wall + time.monotonic() - self.started_monotonic)

    def identity(self, pid):
        return d.identity(pid)

    def scan(self):
        result = {}
        for entry in Path('/proc').iterdir():
            if entry.name.isdigit():
                try:
                    row = self.identity(int(entry.name))
                    if row['state'] not in ('Z', 'X'):
                        result[row['pid']] = row
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
        return result

    def excluded(self):
        return d.ancestors()

    def signal(self, record, signum):
        try:
            if not same_identity(record, self.identity(record['pid'])):
                return
            # pidfd closes the final PID reuse race between verification and signal.
            fd = os.pidfd_open(int(record['pid']))
            try:
                if same_identity(record, self.identity(record['pid'])):
                    signal.pidfd_send_signal(fd, signum)
            finally:
                os.close(fd)
        except (FileNotFoundError, ProcessLookupError):
            return

    def original(self):
        return d.load(RUN / 'status.json')

    def locks_free(self):
        import fcntl
        handles = []
        try:
            for path in (RUN / 'control/lifetime.lock', RUN / 'results/epoch1/.run.lock'):
                handle = path.open('r+b')
                handles.append(handle)
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
            return True
        finally:
            for handle in handles:
                handle.close()

    def verify(self):
        return d.readiness()

    def resume(self):
        # Launcher ancestry intentionally includes this supervisor. Its broad
        # run-process guard still rejects every unrelated sibling/descendant.
        result = subprocess.run([str(d.ROOT / '.venv-cuda/bin/python'), '-B',
            str(RUN / 'detached.py'), 'launch', '--resume'], cwd=d.ROOT,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
            close_fds=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        if result.returncode:
            raise RuntimeError('Original resume failed: ' + result.stderr[-4000:] + result.stdout[-4000:])
        return json.loads(result.stdout)


class Supervisor:
    def __init__(self, root, policy, system, previous=None):
        self.root, self.policy, self.system = Path(root), policy, system
        self.control = self.root / 'control/wall15min'
        self.journal = Journal(self.root / 'results/epoch1/events.jsonl')
        self.windows, self.row_count = {}, -1
        self.state = copy.deepcopy(previous) if previous else dict(schema='case-wall-status/v1',
            status='armed', handled={}, witnessed={}, pending=None, attached_attempt=None)
        self.state['supervisor_started_at'] = d.now()
        self.restart_ambiguous = bool(previous and previous.get('pending'))
        self.last_saved = None
        self.last_original = None

    def save(self):
        self.state['updated_at'] = d.now()
        d.atomic(self.control / 'status.json', self.state, root=self.root)
        self.last_saved = self.system.time()

    def stop(self, reason, status='attention'):
        self.state.update(status=status, reason=reason)
        self.save()
        return False

    def alive(self, record):
        if not record:
            return False
        try:
            current = self.system.identity(record['pid'])
            return same_identity(record, current) and current.get('state') not in ('Z', 'X')
        except (FileNotFoundError, ProcessLookupError):
            return False

    def discover(self, original):
        exclusions = set(self.system.excluded())
        if original.get('controller'):
            exclusions.add(int(original['controller']['pid']))
        known = self.state.get('witnessed', {})
        observed = self.system.scan()
        owned = ownership(original.get('worker'), observed, known, exclusions)
        self.state['witnessed'] = {str(pid): row for pid, row in owned.items()}
        return owned

    def begin_stop(self, original, reason, window=None, allow_resume=False, category='policy_stop'):
        # Narrow startup exception: before the controller publishes a worker,
        # stop that authenticated controller so it cannot spawn after we exit.
        authority = original
        startup_controller = None
        if not original.get('worker') and self.alive(original.get('controller')):
            startup_controller = original['controller']
            authority = dict(original, worker=startup_controller, controller=None)
        owned = self.discover(authority)
        if not owned and category not in ('phase_policy_stop', 'operator_pause'):
            return self.stop(reason + '; no authenticated live worker remains')
        prior = self.state.get('pending')
        if prior:
            d.atomic(self.control / 'interventions' / (prior['receipt_id'] + '.json'), prior, root=self.root)
        pending = dict(category=category, reason=reason, allow_resume=allow_resume,
            original_attempt=original.get('attempt_id'), controller=authority.get('controller'),
            worker=authority.get('worker'), startup_controller=startup_controller,
            targets={str(pid): row for pid, row in owned.items()},
            term_epoch=self.system.time(), freeze_sent=[], term_sent=[], kill_sent=[], resume_attempted=False,
            window=copy.deepcopy(window), receipt_id=uuid.uuid4().hex)
        if window:
            pending.update(first_started_epoch=window['first_started_epoch'], iteration=window['iteration'])
        self.state.update(status='terminating', pending=pending)
        self.save()  # Durable authority and intent precede the first signal.
        self.signal_targets(signal.SIGSTOP)
        self.signal_targets(signal.SIGSTOP)  # Rescan after stopping parents to catch their final forks.
        self.signal_targets(signal.SIGTERM)
        if category == 'wall_timeout':
            self.signal_targets(signal.SIGKILL)
        return True

    def signal_targets(self, signum):
        pending = self.state['pending']
        original = dict(worker=pending['worker'], controller=pending['controller'])
        owned = self.discover(original)
        pending['targets'].update({str(pid): row for pid, row in owned.items()})
        sent = pending['freeze_sent'] if signum == signal.SIGSTOP else (
            pending['term_sent'] if signum == signal.SIGTERM else pending['kill_sent'])
        for row in list(pending['targets'].values()):
            key = f"{row['boot_id']}:{row['pid']}:{row['start_ticks']}"
            if key not in sent and self.alive(row):
                sent.append(key)
                self.save()
                self.system.signal(row, signum)

    def receipt(self):
        pending = self.state['pending']
        path = self.control / 'receipts' / (pending['receipt_id'] + '.json')
        if not path.exists():
            value = dict(schema='case-wall-receipt/v1', writer_stopped_at=d.now(),
                policy=self.policy, intervention=copy.deepcopy(pending), original=self.system.original(),
                original_journal_sha256=d.sha(self.journal.path))
            d.atomic(path, value, root=self.root)
        events = self.control / 'events.jsonl'
        prior = events.read_text().splitlines() if events.exists() else []
        if not any(json.loads(line).get('receipt_id') == pending['receipt_id'] for line in prior):
            row = dict(event_type='CaseWallTimeLimitExceeded' if pending['category'] == 'wall_timeout'
                       else 'CaseWallSupervisorStopped', timestamp=d.now(), receipt_id=pending['receipt_id'],
                       receipt=str(path.relative_to(self.root)), reason=pending['reason'],
                       iteration=pending.get('iteration'))
            with events.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                os.fsync(stream.fileno())

    def dispatch_resume(self, pending, window):
        original = self.system.original()
        if (self.root / 'phase_stop.json').exists() or original.get('status') == 'policy_stopped':
            return self.handle_phase_stop(original)
        if (self.control / 'pause.json').exists():
            return self.stop('Operator pause before resume', 'paused')
        if pending.get('resume_attempted'):
            return self.stop('Prior resume intent is ambiguous; no repeated launch')
        rows = self.journal.read()
        if self.journal.pending:
            return self.stop('Incomplete original journal tail after writer exit; manual reconciliation required')
        if self.system.time() >= self.policy['deadline_epoch']:
            return self.stop('Original seven-day deadline expired')
        if self.system.verify() != self.policy['original_readiness_sha256']:
            return self.stop('Original readiness changed')
        pending['budget_before'] = recovery_budget(self.root, window)
        pending['protection_before'] = protection_snapshot(rows)
        if (pending['protection_before']['incumbent_candidate_id'] != window['frozen']['incumbent_candidate_id']
                or pending['protection_before']['protected_case_ids'] != window['frozen']['protected_case_ids']):
            return self.stop('Timed-out transaction does not preserve current incumbent/protection')
        if original.get('attempt_id') != pending['original_attempt']:
            return self.stop('Original attempt changed before resume')
        if original.get('deadline_epoch') != self.policy['deadline_epoch']:
            return self.stop('Original deadline changed before resume')
        pending.update(resume_attempted=True, recovery_started_epoch=self.system.time(), window=window)
        self.state['status'] = 'recovering'
        self.save()  # Exactly one possible dispatch, even if launcher or supervisor crashes.
        result = self.system.resume()
        pending['resume_result'] = result
        self.state['attached_attempt'] = result['attempt_id']
        self.state['witnessed'] = {}
        self.save()
        return True

    def advance_stop(self):
        pending = self.state['pending']
        self.signal_targets(signal.SIGSTOP)
        self.signal_targets(signal.SIGTERM)
        elapsed = self.system.time() - pending['term_epoch']
        if pending['category'] == 'wall_timeout' or elapsed >= self.policy['term_grace_seconds']:
            self.signal_targets(signal.SIGKILL)
        survivors = [row for row in pending['targets'].values() if self.alive(row)]
        if survivors or self.alive(pending['controller']) or not self.system.locks_free():
            if elapsed >= self.policy['drain_seconds']:
                return self.stop('Termination or original lock drain failed; no resume')
            return True
        self.receipt()  # Never write intervention event while original writer is active.
        if not pending['allow_resume']:
            if pending['category'] == 'phase_policy_stop':
                proof = self.state['phase_stop']['receipt']
                rows = self.journal.read()
                if self.journal.pending or proof['events_sha256'] != d.sha(self.journal.path):
                    return self.stop('Intentional phase stop journal is incomplete or hash mismatched')
                if proof['last_sequence'] != (rows[-1]['sequence'] if rows else 0):
                    return self.stop('Intentional phase stop journal sequence mismatched')
                snapshot = protection_snapshot(rows)
                if (proof['incumbent_candidate_id'] != snapshot['incumbent_candidate_id']
                        or proof['protected_case_ids'] != snapshot['protected_case_ids']):
                    return self.stop('Intentional phase stop incumbent/protection evidence mismatched')
                return self.stop(pending['reason'], 'policy_stopped')
            return self.stop(pending['reason'], 'paused' if pending['category'] == 'operator_pause' else 'attention')
        rows = self.journal.read()
        self.windows, self.row_count = patch_windows(rows), len(rows)
        window = self.windows.get(pending['window']['logical_operation_id'])
        if not window:
            return self.stop('Timed-out transaction disappeared')
        try:
            return self.dispatch_resume(pending, window)
        except Exception as error:
            return self.begin_stop(self.system.original(), 'Recovery dispatch failed: ' + str(error),
                                   window, False, 'recovery_stop')

    def recover(self, original, rows):
        pending = self.state['pending']
        window = self.windows[pending['window']['logical_operation_id']]
        try:
            recovery_deadline = pending['recovery_started_epoch'] + self.policy['recovery_seconds']
            before, current = pending['budget_before'], load_budget(self.root, window)
            for key in ('identity', 'caps', 'charges', 'tokens', 'attempt_count'):
                if current.get(key) != before.get(key):
                    raise ValueError('Recovery changed repair ledger ' + key)
            if any(current['spent'][k] != before['spent'][k] for k in COUNTERS):
                raise ValueError('Recovery charged new editing work')
            if current.get('active_attempt') not in (None, before['active_attempt']):
                raise ValueError('Recovery created or changed an active editing attempt')
            relevant = [row for row in rows if row.get('payload', {}).get('iteration') == window['iteration']]
            forbidden = {'CandidateFinalized', 'AcceptanceDecided', 'TrainingProtectionDecided',
                         'HistoryAcceptanceDecided', 'HistoricalCasePassed',
                         'DevelopmentGateDecided', 'ModelUsageObserved', 'EvaluationAttemptStarted',
                         'EvaluationAttemptCompleted'}
            if any(row['event_type'] in forbidden or (row['event_type'] == 'EvaluationStarted'
                   and row['payload'].get('purpose') != 'train_before') for row in relevant
                   if epoch(row['timestamp']) >= pending['recovery_started_epoch']):
                raise ValueError('Recovery attempted candidate evaluation or acceptance')
            for row in relevant:
                if row['event_type'] == 'SessionCompleted' and row['payload'].get('stage') == 'proposal.patch':
                    if epoch(row['timestamp']) > recovery_deadline:
                        raise TimeoutError('Recovery session completion exceeded 300 wall seconds')
                    output = row['payload'].get('result', {}).get('structured_output', {})
                    if output.get('updates') != {}:
                        raise ValueError('Recovery submitted a nonempty or ambiguous patch')
            completion = window.get('completion')
            protection_after = protection_snapshot(rows, completion['sequence'] if completion else None)
            if protection_after != pending['protection_before']:
                raise ValueError('Recovery changed the accepted incumbent or cumulative protected cases')
            if completion:
                if epoch(completion['timestamp']) > recovery_deadline:
                    raise TimeoutError('Recovery iteration completion exceeded 300 wall seconds')
                p = completion['payload']
                if (p.get('accepted') is not False or p.get('outcome') != 'mutation_rejected'
                        or p.get('resulting_candidate_id') != window['frozen']['incumbent_candidate_id']
                        or current.get('active_attempt') is not None
                        or current['spent']['active_seconds'] < current['caps']['active_seconds']
                        or not any(c.get('id') == before['active_attempt']['id']
                                   and c.get('status') == 'abandoned_conservative' for c in current['closed_attempts'])):
                    raise ValueError('Recovery completion did not prove conservative no-op')
                if not any(r['event_type'] == 'SessionCompleted' and r['payload'].get('stage') == 'proposal.patch'
                           for r in relevant) or not any(r['event_type'] == 'MutationRejected' for r in relevant):
                    raise ValueError('Recovery completion lacks session/mutation evidence')
                self.state['handled'][window['logical_operation_id']] = dict(receipt_id=pending['receipt_id'],
                    recovered_at=d.now(), completion_sequence=completion['sequence'],
                    protection_before=pending['protection_before'], protection_after=protection_after)
                self.state.update(status='watching', pending=None)
                self.save()
                return True
            if self.system.time() >= recovery_deadline:
                raise TimeoutError('Bounded no-edit recovery exceeded 300 wall seconds')
            if original.get('status') == 'failed':
                raise RuntimeError('Original recovery failed; no general retry')
            if original.get('attempt_id') != self.state['attached_attempt']:
                raise RuntimeError('Original attempt changed during recovery')
            return True
        except Exception as error:
            return self.begin_stop(original, 'Recovery stopped: ' + str(error), window, False, 'recovery_stop')

    def emergency_stop(self, reason):
        """Last-resort containment cannot depend on journals, scans, or disk writes."""
        original, pending = self.last_original or {}, self.state.get('pending') or {}
        records = dict(self.state.get('witnessed', {}))
        records.update(pending.get('targets', {}))
        if original.get('worker'):
            records['worker'] = original['worker']
        elif original.get('controller'):
            records['startup_controller'] = original['controller']
        errors = []
        excluded = set(self.system.excluded())
        protected_controller = original.get('controller') if original.get('worker') else None
        for signum in (signal.SIGSTOP, signal.SIGKILL):
            for row in records.values():
                if row['pid'] in excluded or same_identity(row, protected_controller):
                    continue
                try:
                    self.system.signal(row, signum)
                except BaseException as error:
                    errors.append(f"pid {row.get('pid')}: {type(error).__name__}: {error}")
        self.state.update(status='attention', reason=reason, emergency_signal_errors=errors)
        if self.state.get('pending'):
            self.state['pending']['allow_resume'] = False
        try:
            self.save()
        except BaseException:
            pass
        return False

    def fail_closed(self, reason):
        try:
            if self.state.get('status') == 'terminating':
                return self.emergency_stop(reason)
            original = self.last_original
            if original:
                return self.begin_stop(original, reason, allow_resume=False)
            return self.stop(reason + '; no prior authenticated original identity')
        except BaseException as error:
            return self.emergency_stop(reason + '; containment fallback: ' + str(error))

    def tick(self):
        try:
            return self._tick()
        except BaseException as error:
            return self.fail_closed(f'Supervisor error: {type(error).__name__}: {error}')

    def handle_phase_stop(self, original):
        """A legacy phase stop is incompatible with this run and disables recovery."""
        if self.state.get('pending'):
            self.state['pending']['allow_resume'] = False
        path, valid, evidence = self.root / 'phase_stop.json', False, {}
        try:
            proof = d.load(path)
            evidence = dict(sha256=d.sha(path), receipt=proof)
        except Exception as error:
            evidence = {'error': f'{type(error).__name__}: {error}'}
        self.state['phase_stop'] = dict(evidence, valid=valid, observed_at=d.now())
        reason = 'Unexpected phase stop in history-only run; automatic recovery disabled'
        category = 'policy_stop'
        if self.state['status'] == 'terminating':
            self.state['pending'].update(allow_resume=False, category=category, reason=reason)
            self.save()
            return self.advance_stop()
        return self.begin_stop(original, reason, category=category)

    def _tick(self):
        if self.state['status'] in ('attention', 'paused', 'policy_stopped', 'complete'):
            return False
        original = self.system.original()
        self.last_original = original
        if (self.root / 'phase_stop.json').exists() or original.get('status') == 'policy_stopped':
            return self.handle_phase_stop(original)
        if self.state['status'] == 'terminating':
            if (self.control / 'pause.json').exists():
                self.state['pending'].update(allow_resume=False, category='operator_pause', reason='Operator pause')
            return self.advance_stop()
        if (self.control / 'pause.json').exists():
            if self.alive(original.get('worker')) or self.alive(original.get('controller')) or self.state.get('witnessed'):
                return self.begin_stop(original, 'Operator pause; no automatic original resume', category='operator_pause')
            return self.stop('Operator pause; no automatic original resume', 'paused')
        clock = self.system.time()
        if clock < self.state.get('max_observed_epoch', clock):
            return self.begin_stop(original, 'Observed clock regressed; deadline cannot be extended')
        self.state['max_observed_epoch'] = clock
        rows = self.journal.read()
        if len(rows) != self.row_count:
            self.windows, self.row_count = patch_windows(rows), len(rows)
        if self.restart_ambiguous:
            self.restart_ambiguous = False
            return self.begin_stop(original, 'Supervisor restarted with ambiguous intervention; no repeated resume')
        if (original.get('deadline_epoch') != self.policy['deadline_epoch']
                or original.get('readiness_sha256') != self.policy['original_readiness_sha256']
                or self.system.time() >= self.policy['deadline_epoch']):
            if self.state['status'] != 'terminating':
                return self.begin_stop(original, 'Original deadline/readiness invalid or expired')
        self.discover(original)
        if self.state['status'] == 'recovering':
            return self.recover(original, rows)
        if original.get('status') == 'complete':
            return self.stop('Original experiment completed', 'complete')
        if self.state['attached_attempt']:
            if original.get('attempt_id') != self.state['attached_attempt']:
                return self.begin_stop(original, 'Unexpected external original attempt; no automatic retry')
            if original.get('status') == 'failed' or not self.alive(original.get('controller')):
                if self.alive(original.get('worker')) or self.state.get('witnessed'):
                    return self.begin_stop(original, 'Original controller failed or exited; stop orphan worker without retry')
                return self.stop('Original run failed or controller exited; no general automatic retry')
        elif original.get('status') == 'running' and self.alive(original.get('worker')):
            self.state.update(attached_attempt=original['attempt_id'], status='watching')
            self.save()
        else:
            if self.last_saved is None or self.system.time() - self.last_saved >= 10:
                self.save()
            return True
        for window in self.windows.values():
            if window['iteration'] < self.policy['first_iteration'] or window['logical_operation_id'] in self.state['handled']:
                continue
            if window['late_terminal']:
                return self.begin_stop(original, 'Patch terminal event exceeded wall deadline; manual reconciliation required',
                                       window, False, 'wall_timeout')
            if not window['terminal'] and self.system.time() >= window['first_started_epoch'] + self.policy['wall_seconds']:
                return self.begin_stop(original, 'Patch exceeded 900 wall seconds', window, True, 'wall_timeout')
        if self.last_saved is None or self.system.time() - self.last_saved >= 10:
            self.save()
        return True


def seal(first_iteration):
    d.assert_context()
    control = RUN / 'control/wall15min'
    original = d.load(RUN / 'status.json')
    readiness = d.readiness()
    policy = dict(schema='case-wall-policy/v1', first_iteration=first_iteration, wall_seconds=900,
                  recovery_seconds=300, term_grace_seconds=5, poll_seconds=0.2, drain_seconds=40,
                  deadline_epoch=original['deadline_epoch'], original_readiness_sha256=readiness, run_root=str(RUN))
    validate_policy(policy, RUN, readiness, original['deadline_epoch'])
    manifest = dict(schema='case-wall-readiness/v1', original_readiness_sha256=readiness,
                    files={SOURCE.name: d.sha(SOURCE), 'test_case_wall_supervisor.py': d.sha(SOURCE.with_name('test_case_wall_supervisor.py'))},
                    policy_sha256=digest(policy))
    for name, value in (('policy.json', policy), ('readiness.json', manifest)):
        path = control / name
        if path.exists() and d.load(path) != value:
            raise RuntimeError('Existing wall policy/seal differs; refusing reset: ' + name)
        if not path.exists():
            d.atomic(path, value)
    return manifest


def verified_policy():
    d.assert_context()
    control = RUN / 'control/wall15min'
    policy, manifest = d.load(control / 'policy.json'), d.load(control / 'readiness.json')
    original = d.load(RUN / 'status.json')
    ready = d.readiness()
    validate_policy(policy, RUN, ready, original['deadline_epoch'])
    if manifest.get('schema') != 'case-wall-readiness/v1' or manifest.get('policy_sha256') != digest(policy):
        raise RuntimeError('Wall policy seal mismatch')
    if manifest.get('original_readiness_sha256') != ready:
        raise RuntimeError('Original readiness seal mismatch')
    required = {'case_wall_supervisor.py', 'test_case_wall_supervisor.py'}
    if set(manifest.get('files', {})) != required:
        raise RuntimeError('Incomplete wall readiness manifest')
    d.verify_files(SOURCE.parent, manifest['files'])
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('Race-free Linux pidfd signaling is required')
    return policy


def launch():
    import fcntl
    policy = verified_policy()
    control = RUN / 'control/wall15min'
    if (RUN / 'phase_stop.json').exists():
        raise RuntimeError('Unexpected phase stop exists; history-only launch/resume forbidden')
    if (control / 'pause.json').exists():
        raise RuntimeError('Persistent operator pause exists; inspect before explicit removal')
    with (control / 'lifetime.lock').open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = d.load(control / 'status.json') if (control / 'status.json').exists() else None
        if prior and prior.get('status') in ('attention', 'paused', 'policy_stopped', 'complete'):
            raise RuntimeError('Supervisor stopped; inspect durable status before any manual reconciliation')
        attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8]
        command = [str(d.ROOT / '.venv-cuda/bin/python'), '-u', '-B', str(SOURCE), 'run',
                   '--lock-fd', str(handle.fileno())]
        intent = dict(attempt_id=attempt, supervisor_policy_sha256=digest(policy),
                      started_at=d.now())
        d.atomic(control / 'launch_intent.json', intent)
        child = d.spawn_detached(command, control / 'logs' / (attempt + '.log'), handle.fileno(),
            environment=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        result = dict(intent, supervisor=d.identity(child.pid), detached=True)
        d.atomic(control / 'launch.json', result)
        return result


def run(lock_fd):
    import fcntl
    policy = verified_policy()
    control = RUN / 'control/wall15min'
    lock = control / 'lifetime.lock'
    if (Path(os.readlink(f'/proc/self/fd/{lock_fd}')).resolve() != lock
            or os.fstat(lock_fd).st_ino != lock.stat().st_ino):
        raise RuntimeError('Supervisor inherited lock mismatch')
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d.ignore_hup()
    previous = d.load(control / 'status.json') if (control / 'status.json').exists() else None
    subject = Supervisor(RUN, policy, System(), previous=previous)
    subject.state['supervisor'] = d.identity(os.getpid())
    while True:
        started = time.monotonic()
        try:
            if not subject.tick():
                break
        except BaseException as error:
            subject.emergency_stop(f'{type(error).__name__}: {error}')
            break
        time.sleep(max(0, policy['poll_seconds'] - (time.monotonic() - started)))
    return 0 if subject.state['status'] in ('complete', 'paused', 'policy_stopped') else 1


def status():
    control = RUN / 'control/wall15min'
    value = d.load(control / 'status.json') if (control / 'status.json').exists() else {'status': 'not_started'}
    launch_record = d.load(control / 'launch.json') if (control / 'launch.json').exists() else {}
    value.update(observed_at=d.now(), supervisor_alive=d.alive(launch_record.get('supervisor')),
                 pause=(control / 'pause.json').exists(), phase_stop=(RUN / 'phase_stop.json').exists())
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'launch', 'run', 'status', 'pause'))
    parser.add_argument('--first-iteration', type=int, default=0)
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    d.assert_context()
    if args.action == 'seal':
        result = seal(args.first_iteration)
    elif args.action == 'launch':
        result = launch()
    elif args.action == 'run':
        return run(args.lock_fd)
    elif args.action == 'pause':
        d.atomic(RUN / 'control/wall15min/pause.json', dict(paused_at=d.now(), reason='operator_requested'))
        result = {'paused': True, 'scope': 'supervisor exits; no automatic original resume'}
    else:
        result = status()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
