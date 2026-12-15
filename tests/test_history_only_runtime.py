"""The runtime must not turn disabled DEV into a hidden full-TRAIN gate."""
from dataclasses import replace
import unittest
from unittest.mock import patch
from test_development_acceptance_runtime import DevelopmentAcceptanceRuntimeTests
from test_development_acceptance_runtime import RUNTIME
from test_development_acceptance_settings import DevelopmentAcceptanceSettingsTests
from test_development_acceptance import RunState
from autosaddler.v2.prompting.history import build_history_bundle
from types import SimpleNamespace
import asyncio


class HistoryRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.f = DevelopmentAcceptanceRuntimeTests("runTest")
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        h = self.f.host
        h.settings.require_development_improvement = False
        h.settings.history_only_acceptance = True
        h.settings.require_training_protection = True
        h.settings.training_protection_max_failures = 1
        h.settings.protect_skipped_cases = True
        h.settings.batch_size = 1
        h.config = replace(h.config, editor=replace(h.config.editor, max_cases_per_pass=1))
        h.settings.editing = h.config
        h.manifest["splits"]["train"].append("dev")
        h.manifest["splits"]["development"] = []

    def test_only_requested_history_cases_are_generated(self):
        self.f.evaluate(ids=("a",))
        self.assertEqual(self.f.generated, ["a"])
        self.assertEqual(self.f.prefetched, [["a"]])

    def test_runtime_builds_history_gate_without_full_train_fallback(self):
        engine = self.f.build_engine()
        self.assertTrue(engine.policies.history_only_acceptance)
        self.assertFalse(engine.policies.require_development_improvement)
        self.assertIsNone(engine.policies.acceptance.guard_reader)
        self.assertFalse(engine.policies.acceptance.no_regressions)
        self.assertEqual(engine.scenario.development_cases, ())

    def test_recent_window_is_wired_to_engine_and_both_editor_prompts(self):
        h=self.f.host
        h.settings.training_protection_window_size=10
        engine=self.f.build_engine()
        self.assertEqual(engine.policies.training_protection_window_size,10)
        prompt=RUNTIME.editing_system_prompt(h.config,require_training_protection=True,
            history_only_acceptance=True,training_protection_max_failures=1,training_protection_window_size=10)
        self.assertIn('most recent 10',prompt)
        self.assertIn('Failures stay in the window until age eviction',prompt)
        self.assertNotIn('Historical cases and discovered counterexamples are never removed',prompt)
        h.settings.batches_per_epoch=5;h.settings.epochs=1;h.weights.parameters={'weight':None}
        namespace=RUNTIME.EditingPromptPack.session.__globals__
        with patch.dict(namespace,RunState=RunState,build_history_bundle=build_history_bundle,SessionSpec=SimpleNamespace):
            spec=RUNTIME.EditingPromptPack(h).session('diagnose_patch',{'iteration':0,'train_case_ids':['a'],'candidate_ids':['seed']})
            self.assertIn('most recent 10',spec.task_prompt)
            self.assertNotIn('pool includes every previously',spec.task_prompt)

    def test_actual_optimizer_tasks_describe_only_the_authorized_history_gate(self):
        h = self.f.host
        h.settings.batches_per_epoch = 5
        h.settings.epochs = 1
        h.weights.parameters = {"weight": None}
        namespace = RUNTIME.EditingPromptPack.session.__globals__
        # Only schema serialization is adapted; prompt generation and journal history are real.
        with patch.dict(namespace, RunState=RunState, build_history_bundle=build_history_bundle, SessionSpec=SimpleNamespace):
            pack = RUNTIME.EditingPromptPack(h)
            for kind in ("diagnose_patch", "reflect", "evolve"):
                spec = pack.session(kind, {"iteration":0, "train_case_ids":["a"], "candidate_ids":["seed"]})
                self.assertNotIn("full-DEV", spec.task_prompt)
                self.assertNotIn("All active cases must pass", spec.task_prompt)
                self.assertNotIn("Use development aggregates", spec.task_prompt)
                self.assertNotIn("Development is aggregate-only", spec.system_context)
                if kind == "diagnose_patch":
                    self.assertIn("at most 1", spec.task_prompt)

    def test_history_mode_disables_post_optimization_baseline_inference(self):
        evaluator = RUNTIME.EditingEvaluator(self.f.host)
        context = SimpleNamespace(split="test")
        from autosaddler.v2.core.domain import Case
        with self.assertRaisesRegex(ValueError, "baseline.*disabled"):
            asyncio.run(evaluator.evaluate(SimpleNamespace(candidate_id="seed"),
                (Case("test", "test", {}),), context, post_optimization_baseline=True))
        self.assertEqual(self.f.generated, [])


class HistorySettingsTests(unittest.TestCase):
    def setUp(self):
        outer = DevelopmentAcceptanceSettingsTests("runTest")
        outer.setUp()
        self.addCleanup(outer.doCleanups)
        self.f = outer.fixture

    def configure(self):
        f = self.f
        ids = [*f.train_ids, "heldout-0", "heldout-1"]
        f.editing["data"]["edit_case_ids"] = ids
        f.editing["editor"]["max_cases_per_pass"] = 1
        f.evolution.update(history_only_acceptance=True, require_training_protection=True,
            training_protection_max_failures=1, protect_skipped_cases=True,
            development_size=0, batch_size=1, parent_selection_mode="event_triggered",
            fixed_splits={"train":ids, "development":[],
                          "test":[f"heldout-{i}" for i in range(2,6)]})

    def test_empty_dev_is_explicit_and_history_policy_is_pinned(self):
        self.configure()
        try:
            settings = self.f.load()
        except ValueError as error:
            self.fail(f"History-only merged split should be allowed: {error}")
        self.assertEqual(settings.resolved()["training_protection_max_failures"], 1)
        self.assertTrue(settings.resolved()["protect_skipped_cases"])
        self.assertEqual(settings.fixed_splits["development"], [])
        self.f.evolution["history_only_acceptance"] = False
        with self.assertRaises(ValueError):
            self.f.load()

    def test_recent_window_settings_roundtrip_and_order_validation(self):
        self.configure()
        self.f.evolution.update(training_protection_window_size=10,
            initial_protected_case_ids=['edit-a','edit-b'],initial_protected_case_order=['edit-b','edit-a'],
            initial_protection_evaluation_id='pinned')
        settings=self.f.load()
        self.assertEqual(settings.resolved()['training_protection_window_size'],10)
        self.assertEqual(settings.resolved()['initial_protected_case_order'],['edit-b','edit-a'])
        for key,value in [('training_protection_window_size',True),('training_protection_window_size',0),
                          ('initial_protected_case_order',['edit-a']),('initial_protected_case_order',['edit-a','edit-a'])]:
            original=self.f.evolution[key];self.f.evolution[key]=value
            with self.assertRaises(ValueError):self.f.load()
            self.f.evolution[key]=original

    def test_history_policy_rejects_bool_budget_and_conflicting_dev(self):
        self.configure()
        self.f.evolution["training_protection_max_failures"] = True
        with self.assertRaises(ValueError):
            self.f.load()
        self.f.evolution.update(training_protection_max_failures=1, require_development_improvement=True)
        with self.assertRaises(ValueError):
            self.f.load()


if __name__ == "__main__":
    unittest.main()
