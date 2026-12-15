"""Configuration compatibility for the opt-in full-DEV acceptance policy."""

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location(
    "development_acceptance_settings_fixture", ROOT / "tests/test_evolution_settings.py"
)
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)


class DevelopmentAcceptanceSettingsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.EvolutionSettingsTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_default_preserves_legacy_resolved_configuration(self):
        settings = self.fixture.load()
        self.assertIs(getattr(settings, "require_development_improvement", None), False)
        self.assertNotIn("require_development_improvement", settings.resolved())

    def test_enabled_mode_is_loaded_and_pinned_in_resolved_configuration(self):
        self.fixture.evolution["require_development_improvement"] = True
        try:
            settings = self.fixture.load()
        except ValueError as error:
            self.fail(f"The authorized DEV acceptance option was rejected: {error}")
        self.assertIs(settings.require_development_improvement, True)
        self.assertIs(settings.resolved()["require_development_improvement"], True)

    def test_explicit_false_preserves_legacy_resolved_configuration(self):
        self.fixture.evolution["require_development_improvement"] = False
        try:
            settings = self.fixture.load()
        except ValueError as error:
            self.fail(f"The disabled DEV acceptance option was rejected: {error}")
        self.assertIs(settings.require_development_improvement, False)
        self.assertNotIn("require_development_improvement", settings.resolved())

    def test_non_boolean_mode_values_are_rejected(self):
        for value in (1, 0, "true", None, [], {}):
            with self.subTest(value=value):
                self.fixture.evolution["require_development_improvement"] = value
                with self.assertRaisesRegex(
                    ValueError, "require_development_improvement must be a boolean"
                ):
                    self.fixture.load()

    def test_prompt_regression_is_parsed_and_persisted_without_changing_legacy_default(self):
        legacy = self.fixture.load()
        self.assertIsNone(getattr(legacy, "development_max_prompt_regression", None))
        self.assertNotIn("development_max_prompt_regression", legacy.resolved())
        self.fixture.evolution.update(require_development_improvement=True,
                                      development_max_prompt_regression=1)
        settings = self.fixture.load()
        self.assertEqual(settings.development_max_prompt_regression, 1)
        self.assertEqual(settings.resolved()["development_max_prompt_regression"], 1)

    def test_prompt_regression_rejects_non_integer_values_and_disabled_dev_gate(self):
        self.fixture.evolution["require_development_improvement"] = True
        for value in (True, -1, 0.5, "1", []):
            with self.subTest(value=value):
                self.fixture.evolution["development_max_prompt_regression"] = value
                with self.assertRaisesRegex(ValueError, "development_max_prompt_regression"):
                    self.fixture.load()
        self.fixture.evolution.update(require_development_improvement=False,
                                      development_max_prompt_regression=1)
        with self.assertRaisesRegex(ValueError, "full DEV"):
            self.fixture.load()

    def test_initial_protection_is_pinned_and_requires_declared_train_cases(self):
        self.fixture.evolution.update(require_development_improvement=True,
            require_training_protection=True, batch_size=1,
            initial_protected_case_ids=["edit-a"], initial_protection_evaluation_id="sha256:proof")
        self.fixture.editing["editor"]["max_cases_per_pass"] = 1
        settings = self.fixture.load()
        self.assertEqual(settings.initial_protected_case_ids, ("edit-a",))
        self.assertEqual(settings.resolved()["initial_protection_evaluation_id"], "sha256:proof")
        self.assertEqual(settings.resolved()["initial_protected_case_ids"], ["edit-a"])
        for ids, identity in ((["heldout-0"], "sha256:proof"), (["edit-a"], None),
                              ([], "sha256:proof"), (["edit-a", "edit-a"], "sha256:proof")):
            self.fixture.evolution.update(initial_protected_case_ids=ids,
                                          initial_protection_evaluation_id=identity)
            with self.assertRaisesRegex(ValueError, "initial_protec"):
                self.fixture.load()


if __name__ == "__main__":
    unittest.main()
