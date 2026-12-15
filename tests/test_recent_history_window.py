"""Window semantics tested through native evaluation, durable events and recovery."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from test_training_protection import ProtectionEvaluator
from test_development_acceptance import Fixture, RunState, FixedTaskSelectionPolicy
from autosaddler.v2.core.engine import AutoSaddlerEngine
from autosaddler.v2.core.domain import sha256_digest, Case
from autosaddler.v2.core.events import operation_id
from autosaddler.v2.core.policies import extend_protection_history, validate_initial_protection_order


class RecentWindowTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def fixture(self,name='run',*,scores=None,iterations=4,window=2,hook=None,ids=None):
        f=Fixture(self.root/name,iterations=iterations,mode=False,hook=hook)
        f.policies=replace(f.policies,task_selection=FixedTaskSelectionPolicy(batch_size=1),
            require_training_protection=True,history_only_acceptance=True,
            training_protection_max_failures=1,protect_skipped_cases=True,
            training_protection_window_size=window,parent_selection_mode='incumbent_only')
        f.evaluator=ProtectionEvaluator(f,scores or [[1,0,0,0],[1,0,0,0],[0,1,0,0],[0,1,1,0],[0,0,1,1]],[])
        f.scenario=replace(f.scenario,evaluator=f.evaluator,development_cases=(),allow_empty_development=True,
            test_cases=(),train_cases=tuple(Case(f'train-{i}','train',{}) for i in (ids or range(4))))
        return f

    def test_skips_and_accepts_extend_once_failures_remain_until_age_eviction(self):
        f=self.fixture();f.run();state=RunState.replay(f.store.events())
        frozen=f.store.events_of_type('TrainingProtectionFrozen')
        self.assertEqual([list(e.payload['protected_case_ids']) for e in frozen],
            [[],['train-0'],['train-0','train-1'],['train-1','train-2']])
        # train-0 is already failed under version2; it still appears in iteration2 protection.
        self.assertIn((3,'train_protection',('train-0','train-1','train-2')),f.evaluator.calls)
        self.assertEqual(state.protection_history_case_ids,('train-0','train-1','train-2','train-3'))
        self.assertEqual(state.protected_case_ids,('train-2','train-3'))
        self.assertEqual([e.payload['accepted'] for e in f.store.events_of_type('EvolutionRecorded')],[True]*3)
        before=tuple(f.evaluator.calls);f.run()
        self.assertEqual(tuple(f.evaluator.calls),before)
        self.assertEqual(RunState.replay(f.store.events()).protection_history_case_ids,state.protection_history_case_ids)

    def test_rejected_candidate_and_failed_target_do_not_enter_history(self):
        f=self.fixture(scores=[[1,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,1,0,0]])
        f.run();state=RunState.replay(f.store.events())
        self.assertEqual([e.payload['accepted'] for e in f.store.events_of_type('EvolutionRecorded')],[True,False,False])
        self.assertEqual(state.protection_history_case_ids,('train-0','train-1'))
        self.assertEqual(state.protected_case_ids,('train-0','train-1'))

    def test_initial_order_drives_eleventh_addition_eviction_and_never_refreshes(self):
        order=('train-2','train-0','train-3','train-1')
        f=self.fixture(scores=[[1]*14],iterations=10,window=10,ids=[*range(4,14),0,1,2,3])
        initial=tuple(sorted(order));identity=sha256_digest(operation_id(f.store.run_id,'seed','training-protection'))
        def run():
            return AutoSaddlerEngine(store=f.store,scenario=f.scenario,provider=f.provider,policies=f.policies,
                initial_protected_case_ids=initial,initial_protected_case_order=order,
                initial_protection_evaluation_id=identity).run()
        run();frozen=f.store.events_of_type('TrainingProtectionFrozen')
        self.assertEqual(frozen[0].payload['protection_history_case_ids'],list(order))
        # 4 initial + 7 skips: the first-added train-2 has aged out, not sorted-first train-0.
        self.assertNotIn('train-2',frozen[7].payload['protected_case_ids'])
        self.assertIn('train-0',frozen[7].payload['protected_case_ids'])
        state=RunState.replay(f.store.events())
        self.assertEqual(state.protection_history_case_ids,order+tuple(f'train-{i}' for i in range(4,14)))
        self.assertEqual(extend_protection_history(state.protection_history_case_ids,('train-2',),10),
                         (state.protection_history_case_ids,state.protected_case_ids))
        run()

    def test_recovery_at_durable_boundaries_preserves_window_and_consumed_progress(self):
        for boundary in ('HistoricalCasePassed','TrainingProtectionDecided','HistoryAcceptanceDecided','EvolutionRecorded'):
            def crash(event):
                if event.event_type==boundary:raise InterruptedError('durable boundary')
            f=self.fixture(boundary,hook=crash)
            with self.assertRaises(InterruptedError):f.run()
            f.store.transition_hook=None;f.run()
            state=RunState.replay(f.store.events())
            self.assertEqual(state.protection_history_case_ids,tuple(f'train-{i}' for i in range(4)))
            self.assertEqual(len(f.store.events_of_type('HistoricalCasePassed')),1)
            self.assertEqual(len(f.store.events_of_type('EvolutionRecorded')),3)

    def test_frozen_and_final_history_tamper_and_policy_drift_are_rejected(self):
        f=self.fixture();f.run()
        for kind in ('TrainingProtectionFrozen','BestCandidateSelected'):
            for key,value in (('protection_history_case_ids',['forged']),('training_protection_window_size',3),
                              ('protected_case_ids',[])):
                events=tuple(replace(e,payload={**dict(e.payload),key:value}) if e.event_type==kind else e for e in f.store.events())
                with self.assertRaises(ValueError):RunState.replay(events)
        f.policies=replace(f.policies,training_protection_window_size=3)
        with self.assertRaises(ValueError):f.run()

    def test_full_history_default_retains_legacy_behavior(self):
        f=self.fixture(window=None);f.run();state=RunState.replay(f.store.events())
        self.assertEqual([e.payload['accepted'] for e in f.store.events_of_type('EvolutionRecorded')],[True,True,False])
        self.assertEqual(state.protected_case_ids,('train-0','train-1','train-2'))
        self.assertNotIn('training_protection_window_size',f.store.events_of_type('RunStarted')[0].payload)

    def test_window_and_initial_order_validation(self):
        f=self.fixture()
        for value in (0,-1,True,'10'):
            with self.assertRaises(ValueError):replace(f.policies,training_protection_window_size=value)
        with self.assertRaises(ValueError):replace(f.policies,history_only_acceptance=False)
        for order in ((),('train-0','train-0'),('train-1',)):
            with self.assertRaises(ValueError):validate_initial_protection_order(order,('train-0',),10)


if __name__=='__main__':unittest.main()
