"""Real research selection and provider wiring, without GPU or editor transport."""

import ast
import asyncio
import json
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import test_development_acceptance_runtime as host_test

from lrp_editing.config import Config
from lrp_editing.data import Dataset
from lrp_editing.evaluation import Generation, Score, metrics, paired_comparison, record
from lrp_editing.evolution.settings import json_text, write_json4
from lrp_editing.quality import preservation_issues


ROOT = Path(__file__).resolve().parents[1]


class ScalarWeights:
    def __init__(self, root):
        self.root = root
        self.state = "parent"
        self.revision = 0
        self.checkpoints = {}

    def edit(self, state):
        self.state = state
        self.revision += 1

    def changed_names(self):
        return [] if self.state == "parent" else ["weight"]

    def checkpoint(self, name):
        self.checkpoints[name] = self.state

    def restore(self, name):
        self.edit(self.checkpoints[name])

    def reset(self):
        self.edit("parent")

    @contextmanager
    def original_weights(self):
        saved = self.state
        self.state = "parent"
        try:
            yield
        finally:
            self.state = saved


class LocalWorkspace:
    def __init__(self, weights, baseline, root, python):
        self.inputs = root / "inputs"
        self.evaluations = {}

    _json = staticmethod(write_json4)

    def execute(self, code):
        raise AssertionError("This fixture does not execute editor-supplied Python")

    def close(self):
        pass


class ModelToolBoundary:
    def __init__(self, weights, backend, evaluator, dataset, ids, baseline, limits,
                 attributions=None, edited_attribution=None, repair_budget=None):
        self.weights, self.backend, self.evaluator = weights, backend, evaluator
        self.dataset, self.limits = dataset, limits
        self.accessible_ids = frozenset(ids)
        self.baseline = {row["case_id"]: row for row in baseline}
        self.edited_attribution = edited_attribution
        # Match the real EditingTools constructor's optional ledger boundary.
        self.repair_budget = repair_budget
        self.functions, self.schemas = {}, []
        self.forward_passes = self.tool_calls = 0

    def reload_weights(self):
        self.backend.reload_weights(self.weights.revision)

    def budget_status(self):
        return {}


def load_editor_methods():
    # Keep case authorization, generation, official score recording, and selection real.
    tool_path = ROOT / "src/lrp_editing/tools.py"
    tool_tree = ast.parse(tool_path.read_text(encoding="utf-8"))
    base = next(node for node in tool_tree.body if getattr(node, "name", None) == "EditingTools")
    base.bases = [ast.Name(id="ModelToolBoundary", ctx=ast.Load())]
    base.body = [node for node in base.body if getattr(node, "name", None) in {
        "_cases", "_check_budget", "evaluate_cases",
    }]
    namespace = {
        **globals(), "__package__": "lrp_editing", "__spec__": None,
        "NumericWorkspace": LocalWorkspace, "STRING": {"type": "string"},
        "INTEGER": {"type": "integer"}, "_function": lambda name, description, *args: {
            "type": "function", "function": {"name": name, "description": description},
        },
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[base], type_ignores=[])),
                 str(tool_path), "exec"), namespace)
    research_path = ROOT / "src/lrp_editing/research.py"
    research_tree = ast.parse(research_path.read_text(encoding="utf-8"))
    research = next(node for node in research_tree.body if isinstance(node, ast.ClassDef))
    exec(compile(ast.Module(body=[research], type_ignores=[]), str(research_path), "exec"), namespace)
    return namespace["ResearchTools"]


ResearchTools = load_editor_methods()


class DevelopmentAcceptanceEditorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ids = ["a", "b", "c"]
        path = self.root / "input.jsonl"
        path.write_text("".join(json.dumps({
            "key": key, "prompt": key + ": say PASS", "instruction_id_list": ["synthetic:pass"],
            "kwargs": [{}],
        }) + "\n" for key in self.ids), encoding="utf-8")
        self.dataset = Dataset.load(path)
        self.weights = ScalarWeights(self.root / "weights")
        self.backend = SimpleNamespace(
            model=object(), identity="synthetic", reload_weights=lambda revision: None,
            generate=self.generate,
        )
        self.evaluator = SimpleNamespace(score=lambda case, response: Score(
            ("PASS" in response,), ("PASS" in response,),
        ))
        cases = self.dataset.select(self.ids)
        self.baseline = [record(case, gen, self.evaluator.score(case, gen.response))
                         for case, gen in zip(cases, self.generate(cases), strict=True)]
        self.config = Config()

    def generate(self, cases):
        passed = {"parent": {"a"}, "gain": {"b", "c"}, "tie": {"b"}, "bad": set()}[
            self.weights.state
        ]
        return [Generation(
            case.case_id, "PASS " * 100 if case.case_id in passed else "FAIL", "raw", 1, "stop",
            token_ids=(1,),
        ) for case in cases]

    def tools(self, mode=True, official=False):
        return ResearchTools(
            self.weights, self.backend, self.evaluator, self.dataset, self.ids, self.baseline,
            replace(self.config.editor, official_checker_only=official),
            require_development_improvement=mode,
        )

    def test_net_gain_with_individual_regression_becomes_verified_candidate(self):
        tools = self.tools()
        self.weights.edit("gain")
        verification = tools.evaluate_cases(self.ids, "edited")["candidate_verification"]
        self.assertTrue(verification["eligible"], verification["issues"])
        self.assertEqual(tools.best["score"][0], 2)

    def test_tie_is_ineligible_even_when_an_individual_failure_was_fixed(self):
        tools = self.tools()
        self.weights.edit("tie")
        verification = tools.evaluate_cases(self.ids, "edited")["candidate_verification"]
        self.assertFalse(verification["eligible"])
        self.assertIn("No strict-prompt improvement on the complete mini-batch", verification["issues"])
        self.assertIsNone(tools.best)

    def test_default_preserves_official_instruction_regression_veto(self):
        tools = self.tools(mode=False, official=True)
        self.weights.edit("gain")
        verification = tools.evaluate_cases(self.ids, "edited")["candidate_verification"]
        self.assertFalse(verification["eligible"])
        self.assertTrue(any("lost strict instruction" in issue for issue in verification["issues"]))

    def test_partial_batch_never_becomes_a_verified_candidate(self):
        tools = self.tools()
        self.weights.edit("gain")
        result = tools.evaluate_cases(["b", "c"], "edited")
        self.assertNotIn("candidate_verification", result)
        self.assertIsNone(tools.best)

    def test_astra_reset_or_negative_review_cannot_discard_verified_gain(self):
        tools = self.tools()
        self.weights.edit("gain")
        tools.evaluate_cases(self.ids, "edited")
        self.weights.reset()
        tools.submit_candidate("Content concerns; prefer parent", [])
        choice = tools.finalize("completed")
        self.assertEqual(choice["choice"], "official_best")
        self.assertEqual(self.weights.state, "gain")

    def test_unmeasured_edit_falls_back_to_parent(self):
        tools = self.tools()
        self.weights.edit("gain")
        choice = tools.finalize("timeout")
        self.assertEqual(choice["choice"], "parent_fallback")
        self.assertEqual(self.weights.state, "parent")

    def test_actual_provider_passes_acceptance_mode_into_candidate_selection(self):
        source = ROOT / "src/lrp_editing/evolution/provider.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if getattr(node, "name", None) in {
            "CountedBackend", "AstraProvider",
        }]
        test = self

        class LocalEditor:
            client = None

            def __init__(self, config, client):
                pass

            def run(self, content, tools, trace, **kwargs):
                test.weights.edit("gain")
                tools.evaluate_cases(test.ids, "edited")
                test.weights.reset()
                tools.submit_candidate("Astra prefers parent after content review", [])
                return SimpleNamespace(status="completed", summary="diagnostic content concerns")

        class Result:
            def __init__(self, status, value, *args, error=None):
                self.status, self.value, self.error = status, value, error

        namespace = {
            **globals(), "__package__": "lrp_editing.evolution", "__spec__": None,
            "OpenAIEditor": LocalEditor,
            "ArtifactRef": host_test.ArtifactRef, "Cost": host_test.Cost, "SessionResult": Result,
            "experiment_tools": lambda config: ResearchTools, "user_content": lambda *args: [],
            "EvolutionWeightStore": lambda *args: self.weights,
            "editing_system_prompt": host_test.RUNTIME.editing_system_prompt,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        host = SimpleNamespace(
            config=self.config, backend=self.backend, evaluator=self.evaluator,
            dataset=self.dataset, seed_id="sha256:seed", attributions=lambda *args: [],
            manifest={"splits": {"train": self.ids}},
            settings=SimpleNamespace(require_development_improvement=True,
                                     online_attribution=None, editor_transport="openai"),
            read_artifact=lambda ref: {"candidate_id": "sha256:seed", "records": self.baseline},
            space=SimpleNamespace(
                checkout=lambda candidate_id: self.weights.reset(),
                absorb_session_originals=lambda weights: None,
                components=lambda candidate_id: {"weight": "parent"},
                capture=lambda: {"weight": self.weights.state},
            ),
        )
        request = SimpleNamespace(
            timeout_seconds=60, trace_dir=None, workspace=self.root / "session", usage_observer=None,
            spec=SimpleNamespace(kind="diagnose_patch", task_prompt="Improve official score",
                                 workspace_files={"session_context.json": json_text({
                                     "candidate_ids": ["sha256:seed"], "train_case_ids": self.ids,
                                     "evidence": {"uri": "evidence.json", "kind": "evidence"},
                                 })}),
        )
        result = asyncio.run(namespace["AstraProvider"](host).run(request))
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.value["updates"], {"weight": "gain"})


if __name__ == "__main__":
    unittest.main()
