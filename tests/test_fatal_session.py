"""Preparation failures must leave the current mini-batch resumable."""
import tempfile
import unittest
from pathlib import Path

from test_development_acceptance import Fixture
from autosaddler.v2.core.domain import FatalSessionError
from autosaddler.v2.core.engine import AutoSaddlerEngine


class FatalSessionTests(unittest.TestCase):
    def test_preparation_failure_aborts_and_resume_retries_same_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(Path(temporary), dev_scores=[[1, 0, 0], [1, 1, 0]])
            normal = fixture.provider.run
            attempts = []

            async def fail_preparation(request):
                if request.spec.kind == "diagnose_patch":
                    attempts.append(request.operation_id)
                    raise FatalSessionError("initial resident LRP failed")
                return await normal(request)

            fixture.provider.run = fail_preparation

            def engine():
                return AutoSaddlerEngine(store=fixture.store, scenario=fixture.scenario,
                    provider=fixture.provider, policies=fixture.policies, session_retries=0)

            with self.assertRaisesRegex(FatalSessionError, "initial resident LRP failed"):
                engine().run()
            self.assertEqual(len(attempts), 1)
            self.assertEqual(len(fixture.store.events_of_type("SessionFailed")), 1)
            self.assertEqual(len(fixture.store.events_of_type("RunFailed")), 1)
            self.assertFalse(fixture.store.events_of_type("IterationCompleted"))
            self.assertFalse(fixture.store.events_of_type("EvolutionRecorded"))

            fixture.provider.run = normal
            engine().run()
            completed = fixture.store.events_of_type("IterationCompleted")
            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0].payload["iteration"], 0)
            self.assertEqual(sum(call[1] == "train_before" for call in fixture.evaluator.calls), 1)


if __name__ == "__main__":
    unittest.main()
