"""Settings and real host construction for configurable parent scheduling."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_development_acceptance_settings import fixture_module
import test_development_acceptance_runtime as runtime_fixture


class ParentSelectionSettingsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.EvolutionSettingsTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_default_preserves_legacy_resolved_shape(self):
        settings = self.fixture.load()
        self.assertEqual(getattr(settings, "parent_selection_mode", None), "every_case")
        self.assertNotIn("parent_selection_mode", settings.resolved())
        self.assertNotIn("parent_selection_failure_threshold", settings.resolved())

    def test_each_opt_in_mode_is_loaded_and_pinned(self):
        self.fixture.evolution["require_development_improvement"] = True
        for mode in ("event_triggered", "incumbent_only"):
            self.fixture.evolution.update(parent_selection_mode=mode, parent_selection_failure_threshold=7)
            settings = self.fixture.load()
            self.assertEqual(settings.resolved()["parent_selection_mode"], mode)
            self.assertEqual(settings.resolved()["parent_selection_failure_threshold"], 7)

    def test_invalid_modes_thresholds_and_missing_dev_gate_fail_closed(self):
        for value in ("automatic", "", None):
            self.fixture.evolution["parent_selection_mode"] = value
            with self.assertRaisesRegex(ValueError, "parent_selection_mode"):
                self.fixture.load()
        self.fixture.evolution["parent_selection_mode"] = "event_triggered"
        with self.assertRaisesRegex(ValueError, "DEV"):
            self.fixture.load()
        self.fixture.evolution["require_development_improvement"] = True
        for threshold in (0, -1, True, 1.5, None):
            self.fixture.evolution["parent_selection_failure_threshold"] = threshold
            with self.assertRaisesRegex(ValueError, "parent_selection_failure_threshold"):
                self.fixture.load()

    def test_host_build_engine_receives_mode_and_threshold(self):
        fixture = runtime_fixture.DevelopmentAcceptanceRuntimeTests("runTest")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.host.settings.parent_selection_mode = "event_triggered"
        fixture.host.settings.parent_selection_failure_threshold = 7
        engine = fixture.build_engine()
        self.assertEqual(engine.policies.parent_selection_mode, "event_triggered")
        self.assertEqual(engine.policies.parent_selection_failure_threshold, 7)


if __name__ == "__main__":
    unittest.main()
