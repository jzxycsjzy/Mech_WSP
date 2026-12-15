"""Durable precharges shared by every attempt of one repair transaction.

A charge is never refunded when the following operation fails. An unclosed
attempt after a process crash conservatively consumes its remaining active-time
allowance; a retry cannot silently receive a fresh session budget.
"""
import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

KINDS = ('tool', 'forward', 'round', 'write')
ACTIVE = 'active_seconds'


class RepairBudgetExceeded(RuntimeError):
    """The next operation has not been authorized or charged."""


def _json_copy(value):
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('Budget identity/caps must be finite JSON data') from error


class RepairDeadline:
    """MutableDeadline-compatible view whose LRP credits are durable."""

    def __init__(self, budget, attempt_id):
        self.budget = budget
        self.attempt_id = attempt_id

    @property
    def expires_at(self):
        with self.budget._locked():
            state = self.budget._load()
            active = self.budget._owned_active(state)
            if active['id'] != self.attempt_id:
                raise ValueError('Deadline belongs to a different attempt')
            return (self.budget._started + active['allowance_seconds']
                    + active['lrp_credit_seconds'])

    def extend(self, seconds):
        self.budget._credit(seconds)

    def __iadd__(self, seconds):
        self.extend(seconds)
        return self

    def __sub__(self, value):
        return self.expires_at - value

    def __le__(self, value):
        return self.expires_at <= value

    def __gt__(self, value):
        return self.expires_at > value


class RepairBudget:
    def __init__(self, path, identity, caps, *, clock=None):
        self.path = Path(path).resolve()
        self.identity = _json_copy(identity)
        if (not isinstance(self.identity, dict)
                or not isinstance(self.identity.get('transaction_id'), str)
                or not self.identity['transaction_id']):
            raise ValueError('Budget identity requires a stable transaction_id')
        self.caps = _json_copy(caps)
        if not isinstance(self.caps, dict) or set(self.caps) - {*KINDS, ACTIVE}:
            raise ValueError('Unknown budget cap')
        self.caps.setdefault('write', None)
        for kind in KINDS:
            cap = self.caps.get(kind)
            if kind == 'write' and cap is None:
                continue
            if type(cap) is not int or cap < 0:
                raise ValueError(f'{kind} cap must be a nonnegative integer')
        seconds = self.caps.get(ACTIVE)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('active_seconds cap must be finite and positive')
        self._clock = clock or time.monotonic
        self._attempt_id = None
        self._started = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        prior_transaction = self.path.with_suffix(self.path.suffix + '.lock').exists()
        with self._locked():
            if self.path.exists():
                self._load()
            elif prior_transaction:
                raise ValueError('Durable repair budget is missing for an existing transaction')
            else:
                self._save({'schema': 'repair-budget/v1', 'identity': self.identity,
                            'caps': self.caps, 'spent': {k: 0 for k in (*KINDS, ACTIVE)},
                            'charges': [], 'tokens': {}, 'attempt_count': 0,
                            'active_attempt': None, 'closed_attempts': []})

    @property
    def transaction_id(self):
        return self.identity['transaction_id']

    @property
    def attempt_id(self):
        return self._attempt_id

    @contextmanager
    def _locked(self):
        with self.path.with_suffix(self.path.suffix + '.lock').open('a+b') as lock:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0, os.SEEK_END)
                if not lock.tell():
                    lock.write(b'\0')
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == 'nt':
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _load(self):
        try:
            state = json.loads(self.path.read_text())
            if (state['schema'] != 'repair-budget/v1' or state['identity'] != self.identity
                    or state['caps'] != self.caps):
                raise ValueError('Budget identity or caps changed')
            for kind in (*KINDS, ACTIVE):
                value = state['spent'][kind]
                if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                        or (kind in KINDS and type(value) is not int)):
                    raise ValueError('Invalid persisted budget counters')
            for kind in KINDS:
                if sum(c['amount'] for c in state['charges'] if c['kind'] == kind) != state['spent'][kind]:
                    raise ValueError('Budget charge ledger disagrees with counters')
            if not isinstance(state['tokens'], dict) or type(state['attempt_count']) is not int:
                raise ValueError('Invalid persisted budget ledger')
            active = state['active_attempt']
            if active is not None:
                for key in ['allowance_seconds', 'elapsed_seconds', 'lrp_credit_seconds']:
                    if (type(active[key]) not in (int, float) or not math.isfinite(active[key])
                            or active[key] < 0):
                        raise ValueError('Invalid persisted attempt time')
                if active['lrp_credit_seconds'] > active['elapsed_seconds'] + 1e-6:
                    raise ValueError('Persisted LRP credit exceeds elapsed time')
            return state
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError('Unreadable or corrupt repair budget') from error

    def _save(self, state):
        temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            with temporary.open('w') as stream:
                json.dump(state, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            if os.name != 'nt':
                directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)

    def _owned_active(self, state):
        active = state['active_attempt']
        if active is None or active['id'] != self._attempt_id or self._started is None:
            raise ValueError('No active attempt owned by this budget instance')
        return active

    def _elapsed(self, state):
        active = self._owned_active(state)
        elapsed = self._clock() - self._started
        if not math.isfinite(elapsed) or elapsed < active['elapsed_seconds'] - 1e-6:
            raise ValueError('Attempt clock moved backwards')
        active['elapsed_seconds'] = max(elapsed, active['elapsed_seconds'])
        return max(0.0, active['elapsed_seconds'] - active['lrp_credit_seconds'])

    def _spent_values(self, state):
        spent = dict(state['spent'])
        active = state['active_attempt']
        if active is not None:
            if active['id'] == self._attempt_id:
                spent[ACTIVE] += self._elapsed(state)
            else:
                # Another instance cannot know the live process's monotonic clock.
                # Treat its active allowance as unavailable, never as a fresh grant.
                spent[ACTIVE] += active['allowance_seconds']
        return spent

    def snapshot(self):
        with self._locked():
            state = self._load()
            spent = self._spent_values(state)
            remaining = {k: None if self.caps[k] is None else max(0, self.caps[k] - spent[k])
                         for k in (*KINDS, ACTIVE)}
            return {'transaction_id': self.transaction_id, 'caps': dict(self.caps),
                    'spent': spent, 'remaining': remaining,
                    'attempt_count': state['attempt_count'], 'active_attempt': state['active_attempt']}

    def spent(self, kind):
        if kind not in (*KINDS, ACTIVE):
            raise ValueError('Unknown budget kind')
        return self.snapshot()['spent'][kind]

    def remaining(self, kind):
        if kind not in (*KINDS, ACTIVE):
            raise ValueError('Unknown budget kind')
        return self.snapshot()['remaining'][kind]

    def charge(self, kind, amount=1, *, token=None):
        if kind not in KINDS or type(amount) is not int or amount <= 0:
            raise ValueError('Charges require a known kind and positive integer amount')
        if token is not None and (not isinstance(token, str) or not token):
            raise ValueError('Charge token must be a nonempty string')
        with self._locked():
            state = self._load()
            charge = {'kind': kind, 'amount': amount}
            if token is not None and token in state['tokens']:
                if state['tokens'][token] != charge:
                    raise ValueError('Charge token reused for a different operation')
                return False
            spent = self._spent_values(state)
            if spent[ACTIVE] >= self.caps[ACTIVE]:
                raise RepairBudgetExceeded('Repair active-time budget exhausted')
            cap = self.caps[kind]
            if cap is not None and state['spent'][kind] + amount > cap:
                raise RepairBudgetExceeded(f'Repair {kind} budget exhausted')
            state['spent'][kind] += amount
            state['charges'].append({**charge, 'token': token})
            if token is not None:
                state['tokens'][token] = charge
            self._save(state)
            return True

    def begin_attempt(self, attempt_id=None):
        if self._attempt_id is not None:
            raise ValueError('An attempt is already active on this budget instance')
        attempt_id = attempt_id or uuid.uuid4().hex
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError('Attempt ID must be a nonempty string')
        with self._locked():
            state = self._load()
            if state['active_attempt'] is not None:
                active = state['active_attempt']
                state['spent'][ACTIVE] += max(0, self.caps[ACTIVE] - state['spent'][ACTIVE])
                state['closed_attempts'].append({**active, 'status': 'abandoned_conservative'})
                state['active_attempt'] = None
                self._save(state)
                raise RepairBudgetExceeded('Unclosed prior attempt consumed remaining active time')
            allowance = self.caps[ACTIVE] - state['spent'][ACTIVE]
            if allowance <= 0:
                raise RepairBudgetExceeded('Repair active-time budget exhausted')
            if any(row['id'] == attempt_id for row in state['closed_attempts']):
                raise ValueError('Attempt IDs cannot be reused')
            started = self._clock()
            if not math.isfinite(started):
                raise ValueError('Invalid attempt clock')
            state['active_attempt'] = {'id': attempt_id, 'allowance_seconds': allowance,
                                       'elapsed_seconds': 0.0, 'lrp_credit_seconds': 0.0}
            state['attempt_count'] += 1
            self._save(state)
            self._attempt_id, self._started = attempt_id, started
        return RepairDeadline(self, attempt_id)

    def _credit(self, seconds):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('LRP credit must be finite and nonnegative')
        with self._locked():
            state = self._load()
            active = self._owned_active(state)
            self._elapsed(state)
            if active['lrp_credit_seconds'] + seconds > active['elapsed_seconds'] + 1e-6:
                raise ValueError('LRP credit cannot exceed elapsed attempt time')
            active['lrp_credit_seconds'] += seconds
            self._save(state)

    def finish_attempt(self):
        if self._attempt_id is None:
            return
        with self._locked():
            state = self._load()
            elapsed = self._elapsed(state)
            active = state['active_attempt']
            state['spent'][ACTIVE] += elapsed
            state['closed_attempts'].append({**active, 'active_seconds': elapsed, 'status': 'closed'})
            state['active_attempt'] = None
            self._save(state)
            self._attempt_id = self._started = None
