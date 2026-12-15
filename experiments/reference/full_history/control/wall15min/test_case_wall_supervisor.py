"""CPU-only regression tests for the run-specific external wall supervisor."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest import mock

if not hasattr(signal, 'SIGKILL'):
    signal.SIGKILL = 9  # Linux signal number for the process-boundary fake only.
if not hasattr(signal, 'SIGSTOP'):
    signal.SIGSTOP = 19

MODULE = Path(__file__).with_name('case_wall_supervisor.py')
spec = importlib.util.spec_from_file_location('case_wall_supervisor', MODULE)
if MODULE.exists():
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
else:
    w = None

INITIAL_H = ['2467', '2475', '3041', '3223']
TRAINING_IDS = INITIAL_H + ['case', 'case2'] + [f'other{i}' for i in range(373)]


def event(kind, seconds, iteration=0, attempt=1, **payload):
    logical = f'epoch1:iteration:{iteration}:diagnose-patch'
    operation = logical + f':attempt:{attempt}'
    body = dict(iteration=iteration, **payload)
    if kind.startswith('Session'):
        body.update(logical_operation_id=logical, session_id='sha256:' + str(attempt) * 64,
                    stage='proposal.patch')
    elif kind == 'TrainingProtectionFrozen':
        operation = f'epoch1:iteration:{iteration}:training-protection-freeze'
    elif kind == 'MutationRejected':
        operation = f'epoch1:iteration:{iteration}:candidate'
        body['diagnosis_operation_id'] = logical
    elif kind == 'IterationCompleted':
        operation = f'epoch1:iteration:{iteration}'
    return dict(schema_version='autosaddler-event/v1', event_type=kind,
                operation_id=operation, timestamp=datetime.fromtimestamp(seconds, timezone.utc).isoformat(),
                run_id='epoch1', payload=body)


def proc(pid, parent=1, ticks=None, session=None):
    return dict(pid=pid, parent_pid=parent, start_ticks=str(ticks or pid * 10),
                session_id=session or pid, boot_id='boot-one', state='S')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class FakeSystem:
    """Only clock/process/signal/launcher boundaries are fake; journals are real."""
    def __init__(self):
        self.epoch = 1000.0
        self.processes = {10: proc(10), 20: proc(20, 10),
                          21: proc(21, 20, session=21), 77: proc(77)}
        self.signals = []
        self.launches = 0
        self.locked = True
        self.state = dict(status='running', attempt_id='first', deadline_epoch=100000,
                          readiness_sha256='original', controller=proc(10), worker=proc(20, 10))

    def time(self):
        return self.epoch

    def identity(self, pid):
        if pid not in self.processes:
            raise ProcessLookupError(pid)
        return copy.deepcopy(self.processes[pid])

    def scan(self):
        return copy.deepcopy(self.processes)

    def excluded(self):
        return {77}

    def signal(self, record, signum):
        current = self.processes.get(record['pid'])
        if current and w.same_identity(record, current):
            self.signals.append((record['pid'], signum))
            if signum == signal.SIGKILL:
                self.processes.pop(record['pid'], None)

    def original(self):
        return copy.deepcopy(self.state)

    def locks_free(self):
        return not self.locked

    def verify(self):
        return 'original'

    def resume(self):
        self.launches += 1
        self.state = dict(self.state, attempt_id='resumed', status='starting',
                          controller=proc(30), worker=proc(40, 30))
        self.processes.update({30: proc(30), 40: proc(40, 30)})
        self.locked = True
        return {'attempt_id': 'resumed', 'controller': proc(30)}


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(w, 'Supervisor implementation is missing')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.system = FakeSystem()
        self.policy = dict(schema='case-wall-policy/v1', first_iteration=0, wall_seconds=900,
                           recovery_seconds=300, term_grace_seconds=5, poll_seconds=0.2,
                           drain_seconds=40, deadline_epoch=100000,
                           original_readiness_sha256='original', run_root=str(self.root))
        self.rows = [event('RunStarted', 1, seed_candidate={'candidate_id': 'incumbent'},
                           initial_protected_case_ids=INITIAL_H, initial_protection_evaluation_id='seed-protection',
                           evaluation_repetitions=1, history_only_acceptance=True,
                           training_protection_max_failures=1, protect_skipped_cases=True,
                           require_training_protection=True, training_case_ids=TRAINING_IDS,
                           training_protection_schema_version='autosaddler-training-protection/v1'),
                     event('EvaluationCompleted', 2, evaluation={'evaluation_id': 'seed-protection',
                           'candidate_id': 'incumbent', 'purpose': 'train_protection', 'split': 'train', 'iteration': 0,
                           'requested_case_ids': INITIAL_H, 'observations': [{'case_id': case,
                           'candidate_id': 'incumbent', 'split': 'train',
                           'repetition': 0, 'disposition': 'success', 'score': 1.0} for case in INITIAL_H]}),
                     event('TrainingProtectionFrozen', 99,
                           transaction_id='epoch1:iteration:0:repair',
                           incumbent_candidate_id='incumbent', target_case_ids=['case'], protected_case_ids=INITIAL_H)]
        self.rows += [event('SessionStarted', 100)]
        self.write_rows()
        transaction = 'epoch1:iteration:0:repair'
        digest = hashlib.sha256(json.dumps(transaction, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
        self.budget_path = self.root / 'results/epoch1/repair_transactions' / digest / 'budget.json'
        self.budget = dict(schema='repair-budget/v1',
                           identity={'transaction_id': transaction, 'frozen': self.rows[2]['payload']},
                           caps={'tool': 300, 'forward': 50, 'round': 200, 'write': None, 'active_seconds': 7200},
                           spent={'tool': 1, 'forward': 1, 'round': 1, 'write': 0, 'active_seconds': 0},
                           active_attempt={'id': 'sha256:' + '1' * 64, 'allowance_seconds': 7200,
                                           'elapsed_seconds': 15, 'lrp_credit_seconds': 0},
                           closed_attempts=[], charges=[{'kind': 'tool', 'amount': 1},
                                                       {'kind': 'forward', 'amount': 1},
                                                       {'kind': 'round', 'amount': 1}], tokens={}, attempt_count=1)
        save(self.budget_path, self.budget)

    def write_rows(self):
        path = self.root / 'results/epoch1/events.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(dict(row, sequence=i + 1)) + '\n' for i, row in enumerate(self.rows)), encoding='utf-8')

    def start(self):
        self.subject = w.Supervisor(self.root, self.policy, self.system)
        return self.subject

    def drained(self):
        self.system.epoch += 5
        self.subject.tick()
        self.system.processes.pop(10, None)
        self.system.locked = False
        self.system.state['status'] = 'failed'
        self.subject.tick()

    def test_exact_expiry_uses_first_start_across_retry(self):
        self.rows.extend([event('SessionFailed', 300), event('SessionStarted', 800, attempt=2)])
        self.write_rows()
        self.system.epoch = 999.999
        subject = self.start()
        subject.tick()
        self.assertEqual(self.system.signals, [])
        self.system.epoch = 1000
        subject.tick()
        self.assertEqual(subject.state['pending']['first_started_epoch'], 100)
        self.assertIn((20, signal.SIGSTOP), self.system.signals)

    def phase_stop(self):
        value = dict(schema='phase2-policy-stop/v1', stopped=True, reason='current_dev_below125',
                     completed=1, post_seed_accepted=1, current_dev_strict=124,
                     incumbent_candidate_id='incumbent', protected_case_ids=['3041'],
                     events_sha256=hashlib.sha256((self.root / 'results/epoch1/events.jsonl').read_bytes()).hexdigest(),
                     last_sequence=len(self.rows))
        save(self.root / 'phase_stop.json', value)

    def test_legacy_dev_policy_stop_is_rejected_and_prevents_timeout_recovery(self):
        self.start().tick()
        self.phase_stop()
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_phase_stop_during_recovery_stops_without_another_resume(self):
        self.start().tick()
        self.drained()
        self.phase_stop()
        self.subject.tick()
        self.assertIn((40, signal.SIGSTOP), self.system.signals)
        self.assertFalse(self.subject.state['pending']['allow_resume'])
        self.assertEqual(self.system.launches, 1)

    def test_malformed_phase_stop_presence_still_forbids_recovery(self):
        self.start().tick()
        (self.root / 'phase_stop.json').write_text('invalid')
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_controller_policy_stopped_without_receipt_never_resumes(self):
        self.start().tick()
        self.system.state['status'] = 'policy_stopped'
        self.subject.tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_missing_seed_protection_blocks_automatic_recovery(self):
        self.rows[0]['payload']['initial_protected_case_ids'] = []
        self.write_rows()
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_failed_seed_protection_evidence_blocks_recovery(self):
        self.rows[1]['payload']['evaluation']['observations'][0]['score'] = 0
        self.write_rows()
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_frozen_protected_set_must_match_seed_and_accepted_history(self):
        self.rows[2]['payload']['protected_case_ids'] = []
        self.budget['identity']['frozen'] = copy.deepcopy(self.rows[2]['payload'])
        save(self.budget_path, self.budget)
        self.write_rows()
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_protection_snapshot_carries_seed_and_later_accepted_target(self):
        rows = copy.deepcopy(self.rows[:3])
        rows += [event('EvolutionRecorded', 101, accepted=True, candidate_id='accepted-later'),
                 event('IterationCompleted', 102, accepted=True, outcome='accepted',
                       resulting_candidate_id='accepted-later')]
        snapshot = w.protection_snapshot(rows)
        self.assertEqual(snapshot['incumbent_candidate_id'], 'accepted-later')
        self.assertEqual(snapshot['protected_case_ids'], ['2467', '2475', '3041', '3223', 'case'])

    def test_lrp_credits_never_extend_iteration_zero_wall_deadline(self):
        self.budget['active_attempt'].update(elapsed_seconds=899, lrp_credit_seconds=898)
        save(self.budget_path, self.budget)
        self.start().tick()
        self.assertIn((20, signal.SIGKILL), self.system.signals)

    def test_noop_recovery_preserves_later_incumbent_and_expanded_protected_set(self):
        self.rows = copy.deepcopy(self.rows[:3]) + [
            event('EvolutionRecorded', 10, accepted=True, candidate_id='accepted-later'),
            event('IterationCompleted', 11, accepted=True, outcome='accepted', resulting_candidate_id='accepted-later'),
            event('TrainingProtectionFrozen', 99, iteration=1, transaction_id='epoch1:iteration:1:repair',
                  incumbent_candidate_id='accepted-later', protected_case_ids=['2467', '2475', '3041', '3223', 'case'], target_case_ids=['case2']),
            event('SessionStarted', 100, iteration=1)]
        self.write_rows()
        transaction = 'epoch1:iteration:1:repair'
        transaction_digest = hashlib.sha256(json.dumps(transaction).encode()).hexdigest()
        self.budget_path = self.root / 'results/epoch1/repair_transactions' / transaction_digest / 'budget.json'
        self.budget['identity'] = {'transaction_id': transaction, 'frozen': copy.deepcopy(self.rows[-2]['payload'])}
        save(self.budget_path, self.budget)
        self.start().tick()
        self.drained()
        consumed = copy.deepcopy(self.budget)
        consumed['closed_attempts'].append(dict(consumed['active_attempt'], status='abandoned_conservative'))
        consumed['active_attempt'] = None
        consumed['spent']['active_seconds'] = 7200
        save(self.budget_path, consumed)
        self.rows.extend([event('SessionFailed', 1006, iteration=1),
            event('SessionStarted', 1007, iteration=1, attempt=2),
            event('SessionCompleted', 1008, iteration=1, attempt=2,
                  result={'status': 'completed', 'structured_output': {'updates': {}}}),
            event('MutationRejected', 1008, iteration=1, accepted=False),
            event('IterationCompleted', 1009, iteration=1, accepted=False, outcome='mutation_rejected',
                  resulting_candidate_id='accepted-later')])
        self.write_rows()
        self.system.state['status'] = 'running'
        self.subject.tick()
        self.assertEqual(self.subject.state['status'], 'watching')
        after = self.subject.state['handled']['epoch1:iteration:1:diagnose-patch']['protection_after']
        self.assertEqual(after['incumbent_candidate_id'], 'accepted-later')
        self.assertEqual(after['protected_case_ids'], ['2467', '2475', '3041', '3223', 'case'])

    def test_terminal_patch_excludes_outer_dev(self):
        self.rows.append(event('SessionCompleted', 999, result={'structured_output': {'updates': {'x': 'y'}}}))
        self.write_rows()
        self.system.epoch = 10000
        self.start().tick()
        self.assertEqual(self.system.signals, [])

    def test_late_completed_patch_stops_without_resume(self):
        self.rows.append(event('SessionCompleted', 1000.01))
        self.write_rows()
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_ownership_includes_isolated_session_excludes_self_unrelated_controller(self):
        self.system.processes[99] = proc(99, 1)
        self.start().tick()
        pids = {pid for pid, _ in self.system.signals}
        self.assertEqual(pids, {20, 21})

    def test_witnessed_orphan_remains_owned_but_reused_pid_does_not(self):
        self.system.epoch = 999
        subject = self.start()
        subject.tick()
        self.system.processes[21]['parent_pid'] = 1
        self.system.processes[22] = proc(22, 20)
        self.system.processes[21] = proc(21, 1, ticks=999)
        self.system.epoch = 1000
        subject.tick()
        self.drained()
        self.assertIn((22, signal.SIGKILL), self.system.signals)
        self.assertNotIn((21, signal.SIGKILL), self.system.signals)

    def test_deadline_freezes_then_kills_and_waits_for_both_locks_before_one_resume(self):
        subject = self.start()
        subject.tick()
        self.assertFalse((self.root / 'control/wall15min/events.jsonl').exists())
        self.assertLess(self.system.signals.index((20, signal.SIGSTOP)),
                        self.system.signals.index((20, signal.SIGKILL)))
        self.assertIn((20, signal.SIGKILL), self.system.signals)
        self.assertEqual(self.system.launches, 0)
        self.system.processes.pop(10)
        subject.tick()
        self.assertEqual(self.system.launches, 0)
        self.system.locked = False
        self.system.state['status'] = 'failed'
        subject.tick()
        self.assertEqual(self.system.launches, 1)
        subject.tick()
        self.assertEqual(self.system.launches, 1)
        sidecar = (self.root / 'control/wall15min/events.jsonl').read_text()
        self.assertIn('CaseWallTimeLimitExceeded', sidecar)
        self.assertNotIn('CaseWallTimeLimitExceeded', (self.root / 'results/epoch1/events.jsonl').read_text())

    def test_pause_stops_authenticated_worker_and_suppresses_resume(self):
        save(self.root / 'control/wall15min/pause.json', {'reason': 'operator'})
        subject = self.start()
        subject.tick()
        self.assertIn((20, signal.SIGSTOP), self.system.signals)
        self.drained()
        self.assertEqual(subject.state['status'], 'paused')

    def test_pause_during_drain_suppresses_resume(self):
        self.start().tick()
        save(self.root / 'control/wall15min/pause.json', {})
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_general_failure_never_auto_resumes(self):
        self.system.epoch = 500
        subject = self.start()
        subject.tick()
        self.system.state['status'] = 'failed'
        self.system.processes.clear()
        self.assertFalse(subject.tick())
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(subject.state['status'], 'attention')

    def test_dead_controller_cannot_leave_live_orphan_worker(self):
        self.system.epoch = 500
        subject = self.start()
        subject.tick()
        self.system.processes.pop(10)
        self.system.processes[20]['parent_pid'] = 1
        subject.tick()
        self.assertIn((20, signal.SIGSTOP), self.system.signals)
        self.assertEqual(self.system.launches, 0)

    def test_pause_before_worker_publication_stops_only_authenticated_startup_controller(self):
        self.system.state.pop('worker')
        save(self.root / 'control/wall15min/pause.json', {})
        subject = self.start()
        subject.tick()
        self.assertIn((10, signal.SIGSTOP), self.system.signals)
        self.assertIn((20, signal.SIGSTOP), self.system.signals)
        self.assertNotIn((77, signal.SIGSTOP), self.system.signals)

    def test_resume_error_after_spawn_stops_new_worker_without_second_dispatch(self):
        subject = self.start()
        original_resume = self.system.resume
        def partial_launch():
            original_resume()
            raise RuntimeError('Launcher output lost after spawn')
        self.system.resume = partial_launch
        subject.tick()
        self.drained()
        self.assertIn((40, signal.SIGSTOP), self.system.signals)
        self.assertEqual(self.system.launches, 1)

    def test_evidence_write_failure_still_kills_authenticated_worker(self):
        subject = self.start()
        subject.save = mock.Mock(side_effect=OSError('disk full'))
        subject.tick()
        self.assertIn((20, signal.SIGSTOP), self.system.signals)
        self.assertIn((20, signal.SIGKILL), self.system.signals)
        self.assertEqual(self.system.launches, 0)

    def test_failed_process_scan_still_stops_previously_witnessed_descendants(self):
        self.system.epoch = 500
        subject = self.start()
        subject.tick()
        self.system.scan = mock.Mock(side_effect=OSError('proc scan failed'))
        subject.tick()
        self.assertIn((20, signal.SIGKILL), self.system.signals)
        self.assertIn((21, signal.SIGKILL), self.system.signals)

    def test_missing_closed_or_wrong_session_budget_blocks_recovery(self):
        for variant in ('missing', 'closed', 'wrong_session'):
            with self.subTest(variant=variant):
                self.system = FakeSystem()
                save(self.budget_path, self.budget)
                if variant == 'missing':
                    self.budget_path.unlink()
                else:
                    bad = copy.deepcopy(self.budget)
                    bad['active_attempt'] = None if variant == 'closed' else dict(bad['active_attempt'], id='other')
                    save(self.budget_path, bad)
                self.start().tick()
                self.drained()
                self.assertEqual(self.system.launches, 0)
                self.assertEqual(self.subject.state['status'], 'attention')

    def test_existing_result_artifact_blocks_recovery(self):
        save(self.root / 'results/epoch1/sessions' / ('1' * 64) / 'result.json', {})
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_recovery_cannot_charge_or_create_an_active_attempt(self):
        self.start().tick()
        self.drained()
        modified = copy.deepcopy(self.budget)
        modified['spent']['tool'] += 1
        save(self.budget_path, modified)
        self.subject.tick()
        self.assertIn((40, signal.SIGTERM), self.system.signals)
        self.assertEqual(self.system.launches, 1)
        self.assertFalse(self.subject.state['pending']['allow_resume'])

    def test_recovery_hard_bound_stops_without_retry(self):
        self.start().tick()
        self.drained()
        self.system.epoch += 300
        self.subject.tick()
        self.assertIn((40, signal.SIGTERM), self.system.signals)
        self.system.epoch += 5
        self.subject.tick()
        self.system.processes.pop(30, None)
        self.system.locked = False
        self.subject.tick()
        self.assertEqual(self.system.launches, 1)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_recovery_noop_preserves_incumbent_and_allows_next_case(self):
        self.start().tick()
        self.drained()
        consumed = copy.deepcopy(self.budget)
        consumed['closed_attempts'].append(dict(consumed['active_attempt'], status='abandoned_conservative'))
        consumed['active_attempt'] = None
        consumed['spent']['active_seconds'] = 7200
        save(self.budget_path, consumed)
        self.rows.extend([event('SessionFailed', 1006), event('SessionStarted', 1007, attempt=2),
                          event('SessionCompleted', 1008, attempt=2,
                                result={'status': 'completed', 'structured_output': {'updates': {}}}),
                          event('MutationRejected', 1008, accepted=False),
                          event('IterationCompleted', 1009, accepted=False, outcome='mutation_rejected',
                                resulting_candidate_id='incumbent')])
        self.write_rows()
        self.system.epoch = 1010
        self.system.state['status'] = 'running'
        self.subject.tick()
        self.assertEqual(self.subject.state['status'], 'watching')
        handled = self.subject.state['handled']['epoch1:iteration:0:diagnose-patch']
        self.assertEqual(handled['protection_after']['protected_case_ids'], ['2467', '2475', '3041', '3223'])
        self.assertEqual(handled['protection_after']['incumbent_candidate_id'], 'incumbent')
        self.assertEqual(self.system.launches, 1)
        self.subject.tick()
        self.assertEqual(self.system.launches, 1)

    def complete_recovery_at(self, session_seconds, completion_seconds, observed_seconds):
        self.start().tick()
        self.drained()
        started = self.subject.state['pending']['recovery_started_epoch']
        consumed = copy.deepcopy(self.budget)
        consumed['closed_attempts'].append(dict(consumed['active_attempt'], status='abandoned_conservative'))
        consumed['active_attempt'] = None
        consumed['spent']['active_seconds'] = 7200
        save(self.budget_path, consumed)
        self.rows.extend([
            event('SessionFailed', started + 1),
            event('SessionStarted', started + 2, attempt=2),
            event('SessionCompleted', started + session_seconds, attempt=2,
                  result={'status': 'completed', 'structured_output': {'updates': {}}}),
            event('MutationRejected', started + session_seconds, accepted=False),
            event('IterationCompleted', started + completion_seconds, accepted=False,
                  outcome='mutation_rejected', resulting_candidate_id='incumbent')])
        self.write_rows()
        self.system.epoch = started + observed_seconds
        self.system.state['status'] = 'running'
        self.subject.tick()

    def test_late_recovery_completion_stops_without_marking_handled(self):
        self.complete_recovery_at(session_seconds=301, completion_seconds=302, observed_seconds=303)
        self.assertEqual(self.subject.state['status'], 'terminating')
        self.assertEqual(self.subject.state['handled'], {})
        self.assertFalse(self.subject.state['pending']['allow_resume'])
        self.assertIn((40, signal.SIGSTOP), self.system.signals)
        self.assertEqual(self.system.launches, 1)

    def test_late_iteration_completion_stops_even_after_timely_empty_patch(self):
        self.complete_recovery_at(session_seconds=299, completion_seconds=301, observed_seconds=302)
        self.assertEqual(self.subject.state['status'], 'terminating')
        self.assertEqual(self.subject.state['handled'], {})
        self.assertFalse(self.subject.state['pending']['allow_resume'])
        self.assertEqual(self.system.launches, 1)

    def test_recovery_completed_at_deadline_is_valid_when_observed_late(self):
        self.complete_recovery_at(session_seconds=299, completion_seconds=300, observed_seconds=303)
        self.assertEqual(self.subject.state['status'], 'watching')
        self.assertIn('epoch1:iteration:0:diagnose-patch', self.subject.state['handled'])
        self.assertNotIn((40, signal.SIGSTOP), self.system.signals)
        self.assertEqual(self.system.launches, 1)

    def test_original_deadline_change_stops_instead_of_granting_extension(self):
        self.system.state['deadline_epoch'] += 100
        self.start().tick()
        self.assertIn((20, signal.SIGTERM), self.system.signals)
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_restart_with_resume_intent_never_relaunches(self):
        subject = self.start()
        subject.tick()
        self.drained()
        prior = json.loads((self.root / 'control/wall15min/status.json').read_text())
        restarted = w.Supervisor(self.root, self.policy, self.system, previous=prior)
        restarted.tick()
        self.assertEqual(self.system.launches, 1)
        self.assertFalse(restarted.state['pending']['allow_resume'])

    def test_partial_tail_after_writer_stopped_blocks_resume(self):
        self.start().tick()
        with (self.root / 'results/epoch1/events.jsonl').open('a') as stream:
            stream.write('{"event_type":')
        self.drained()
        self.assertEqual(self.system.launches, 0)
        self.assertEqual(self.subject.state['status'], 'attention')

    def test_corrupt_journal_stops_authenticated_worker(self):
        self.system.epoch = 500
        subject = self.start()
        subject.tick()
        with (self.root / 'results/epoch1/events.jsonl').open('a') as stream:
            stream.write('invalid\n')
        subject.tick()
        self.assertIn((20, signal.SIGTERM), self.system.signals)

    def test_new_usage_or_lrp_during_recovery_stops_without_retry(self):
        self.start().tick()
        self.drained()
        self.rows.append(event('ModelUsageObserved', 1007, tool_name='lrp'))
        self.write_rows()
        self.subject.tick()
        self.assertIn((40, signal.SIGTERM), self.system.signals)

    def test_readiness_mismatch_stops_without_resume(self):
        self.system.state['readiness_sha256'] = 'changed'
        self.start().tick()
        self.drained()
        self.assertEqual(self.system.launches, 0)

    def test_journal_tolerates_only_partial_last_record(self):
        reader = w.Journal(self.root / 'results/epoch1/events.jsonl')
        self.assertEqual(len(reader.read()), 4)
        with reader.path.open('a') as stream:
            stream.write('{"event_type":')
        self.assertEqual(len(reader.read()), 4)
        with reader.path.open('a') as stream:
            stream.write('invalid}\n')
        with self.assertRaises(ValueError):
            reader.read()


    def passed_history(self):
        rows = copy.deepcopy(self.rows[:3])
        rows += [event('EvaluationCompleted', 100, evaluation={
            'evaluation_id': 'passed-case', 'candidate_id': 'incumbent', 'purpose': 'train_before',
            'split': 'train', 'iteration': 0, 'requested_case_ids': ['case'], 'observations': [
                {'case_id': 'case', 'candidate_id': 'incumbent', 'split': 'train',
                 'repetition': 0, 'disposition': 'success', 'score': 1.0}]}),
            event('HistoricalCasePassed', 101, candidate_id='incumbent', evaluation_id='passed-case', case_ids=['case']),
            event('IterationCompleted', 102, accepted=False, outcome='no_training_failures', resulting_candidate_id='incumbent')]
        return rows

    def test_already_passing_case_expands_history_without_changing_incumbent(self):
        snapshot = w.protection_snapshot(self.passed_history())
        self.assertEqual(snapshot['incumbent_candidate_id'], 'incumbent')
        self.assertEqual(snapshot['protected_case_ids'], ['2467', '2475', '3041', '3223', 'case'])

    def test_next_repair_must_freeze_the_history_including_already_passing_case(self):
        rows = self.passed_history() + [event('TrainingProtectionFrozen', 110, iteration=1,
            transaction_id='epoch1:iteration:1:repair', incumbent_candidate_id='incumbent',
            target_case_ids=['case2'], protected_case_ids=['2467', '2475', '3041', '3223', 'case']),
            event('EvolutionRecorded', 111, iteration=1, accepted=True, candidate_id='next'),
            event('IterationCompleted', 112, iteration=1, accepted=True, resulting_candidate_id='next')]
        snapshot = w.protection_snapshot(rows)
        self.assertEqual(snapshot['incumbent_candidate_id'], 'next')
        self.assertEqual(snapshot['protected_case_ids'], ['2467', '2475', '3041', '3223', 'case', 'case2'])
        rows[-3]['payload']['protected_case_ids'] = ['2467', '2475', '3041', '3223']
        with self.assertRaises(ValueError):
            w.protection_snapshot(rows)

    def test_historical_pass_requires_current_incumbent_target_and_complete_official_proof(self):
        variants = [('candidate_id', 'other'), ('evaluation_id', 'missing'), ('case_ids', ['case2']), ('iteration', 1)]
        for key, value in variants:
            with self.subTest(event_field=key):
                rows = self.passed_history()
                rows[4]['payload'][key] = value
                with self.assertRaises(ValueError):
                    w.protection_snapshot(rows)
        for key, value in [('candidate_id', 'other'), ('purpose', 'development'), ('iteration', 1),
                           ('requested_case_ids', ['case2']), ('observations', [])]:
            with self.subTest(evaluation_field=key):
                rows = self.passed_history()
                rows[3]['payload']['evaluation'][key] = value
                with self.assertRaises(ValueError):
                    w.protection_snapshot(rows)
        rows = self.passed_history()
        rows[3]['payload']['evaluation']['observations'][0]['score'] = 0.0
        with self.assertRaises(ValueError):
            w.protection_snapshot(rows)

    def test_history_only_policy_cannot_resume_with_weaker_or_dev_gated_semantics(self):
        variants = [('history_only_acceptance', False), ('training_protection_max_failures', 2),
                    ('protect_skipped_cases', False), ('require_training_protection', False),
                    ('require_development_improvement', True), ('training_case_ids', INITIAL_H),
                    ('training_protection_schema_version', 'unknown')]
        for key, value in variants:
            with self.subTest(key=key):
                rows = copy.deepcopy(self.rows)
                rows[0]['payload'][key] = value
                with self.assertRaises(ValueError):
                    w.protection_snapshot(rows)

    def test_dev_evaluation_is_rejected_even_with_valid_history_only_flags(self):
        rows = copy.deepcopy(self.rows)
        rows.append(event('EvaluationCompleted', 120, evaluation={
            'evaluation_id': 'dev', 'candidate_id': 'incumbent', 'purpose': 'development',
            'split': 'development', 'iteration': 0, 'requested_case_ids': [], 'observations': []}))
        with self.assertRaises(ValueError):
            w.protection_snapshot(rows)

    def test_history_acceptance_during_noop_recovery_is_stopped(self):
        self.start().tick()
        self.drained()
        self.rows.append(event('HistoryAcceptanceDecided', 1007, candidate_id='unexpected'))
        self.write_rows()
        self.subject.tick()
        self.assertIn((40, signal.SIGTERM), self.system.signals)
        self.assertFalse(self.subject.state['pending']['allow_resume'])


class PolicyTests(unittest.TestCase):
    def test_fresh_phase2_seal_requires_no_phase1_activation_proof(self):
        self.assertIsNotNone(w, 'Supervisor implementation is missing')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'control/wall15min/case_wall_supervisor.py'
            source.parent.mkdir(parents=True)
            source.write_text('standalone phase2 source')
            source.with_name('test_case_wall_supervisor.py').write_text('phase2 tests')
            save(root / 'status.json', {'deadline_epoch': 100000})
            real_atomic = w.d.atomic
            def write_local(path, value):
                return real_atomic(path, value, root=root)
            with mock.patch.object(w, 'RUN', root), mock.patch.object(w, 'SOURCE', source), \
                 mock.patch.object(w.d, 'assert_context'), mock.patch.object(w.d, 'readiness', return_value='original'), \
                 mock.patch.object(w.d, 'atomic', side_effect=write_local):
                w.seal(0)
            policy = json.loads((root / 'control/wall15min/policy.json').read_text())
            self.assertEqual(policy['first_iteration'], 0)
            self.assertEqual(policy['deadline_epoch'], 100000)

    def test_policy_rejects_reset_or_weaker_bound(self):
        self.assertIsNotNone(w, 'Supervisor implementation is missing')
        valid = dict(schema='case-wall-policy/v1', first_iteration=0, wall_seconds=900,
                     recovery_seconds=300, term_grace_seconds=5, poll_seconds=0.2,
                     drain_seconds=40, deadline_epoch=100000,
                     original_readiness_sha256='original', run_root='/run')
        w.validate_policy(valid, '/run', 'original', 100000)
        for key, value in [('first_iteration', 1), ('wall_seconds', 901), ('poll_seconds', 1), ('deadline_epoch', 100001),
                           ('original_readiness_sha256', 'changed'), ('run_root', '/other')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                w.validate_policy(dict(valid, **{key: value}), '/run', 'original', 100000)

    def test_system_clock_cannot_extend_deadline_after_wall_clock_moves_back(self):
        self.assertIsNotNone(w, 'Supervisor implementation is missing')
        with mock.patch.object(w.time, 'time', side_effect=[1000, 900]), \
             mock.patch.object(w.time, 'monotonic', side_effect=[50, 60]):
            system = w.System()
            self.assertGreaterEqual(system.time(), 1010)


if __name__ == '__main__':
    unittest.main()
