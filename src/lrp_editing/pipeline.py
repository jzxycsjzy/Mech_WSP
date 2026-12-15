import importlib.metadata
import platform
import shutil
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from .agent import OpenAIEditor
from .attribution import AttributionProvider, provider_from_config
from .backends import Backend, build_backend
from .config import Config
from .data import Dataset
from .editor_policy import experiment_tools
from .evaluation import Evaluator, OfficialIFEval, metrics, paired_comparison, record
from .io import file_hash, write_json, write_jsonl
from .prompts import system_prompt, user_content
from .weights import WeightStore


class Pipeline:
    _editor_tools = staticmethod(experiment_tools)

    def __init__(
        self,
        config: Config,
        backend: Backend | None = None,
        evaluator: Evaluator | None = None,
        editor: OpenAIEditor | None = None,
        attribution: AttributionProvider | None = None,
    ):
        self.config = config
        self.backend = backend
        self.evaluator = evaluator
        self.editor = editor
        self.attribution = attribution
        self._used = False

    def _evaluate(self, dataset: Dataset, cases) -> list[dict]:
        dataset.assert_unchanged()
        generations = self.backend.generate(cases)
        if len(generations) != len(cases):
            raise ValueError("Backend returned the wrong number of generations")
        records = [
            record(case, gen, self.evaluator.score(case, gen.response))
            for case, gen in zip(cases, generations, strict=True)
        ]
        dataset.assert_unchanged()
        return records

    def run(
        self,
        edit: bool = True,
        case_ids: list[str] | None = None,
        checkpoint: Path | None = None,
    ) -> dict:
        if edit and checkpoint:
            raise ValueError("Checkpoint evaluation and new editing are separate operations")
        if self._used:
            raise ValueError(
                "Create a fresh Pipeline/backend for each run to preserve the base model"
            )
        self._used = True
        config = self.config
        tool_class = self._editor_tools(config.editor) if edit else None
        model_directory = Path(config.model.name_or_path).expanduser().resolve()
        if model_directory.is_dir() and Path(config.output_root).resolve().is_relative_to(
            model_directory
        ):
            raise ValueError("Experiment output must be outside the base model directory")
        dataset = Dataset.load(config.data.path)
        cases = dataset.select(case_ids)
        if not cases:
            raise ValueError("At least one case is required")
        dataset.select(config.data.holdout_case_ids)
        dataset.select(config.data.edit_case_ids)
        selected_ids = {c.case_id for c in cases}
        eligible = (
            set(config.data.edit_case_ids)
            if config.data.edit_case_ids is not None
            else selected_ids
        )
        accessible_ids = [
            case.case_id
            for case in cases
            if case.case_id in eligible and case.case_id not in config.data.holdout_case_ids
        ]
        holdout_ids = selected_ids & set(config.data.holdout_case_ids)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        run_dir = Path(config.output_root) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir / "config.json", config.to_dict())
        prompt_file = run_dir / "system_prompt.txt"
        prompt_file.write_text(system_prompt(config.editor), encoding="utf-8")
        manifest = {
            "run_id": run_id,
            "status": "running",
            "dataset_path": str(dataset.source),
            "dataset_sha256": dataset.fingerprint,
            "case_ids": [c.case_id for c in cases],
            "accessible_case_ids": accessible_ids,
            "holdout_case_ids": sorted(holdout_ids),
            "mode": "edit" if edit else "checkpoint_evaluation" if checkpoint else "baseline",
            "editor_prompt_template": config.editor.prompt_template,
            "editor_prompt_sha256": file_hash(prompt_file),
            "weight_edit_policy": config.weights.edit_policy,
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "openai", "safetensors")
            },
        }
        write_json(run_dir / "manifest.json", manifest)
        weights = None
        try:
            if self.evaluator is None:
                self.evaluator = OfficialIFEval(config.data.evaluator_root, config.data.nltk_data)
            if self.backend is None:
                self.backend = build_backend(config.model, config.generation)
            weights = WeightStore(
                self.backend.model, self.backend.identity, run_dir, config.weights
            )
            manifest.update(
                base_fingerprint=weights.base_fingerprint,
                evaluator_provenance=getattr(self.evaluator, "provenance", None),
            )
            write_json(run_dir / "manifest.json", manifest)
            weights.checkpoint("baseline")
            baseline = self._evaluate(dataset, cases)
            write_jsonl(run_dir / "baseline.jsonl", baseline)
            failures = [r for r in baseline if not r["score"]["strict_prompt"]]
            write_jsonl(run_dir / "failures.jsonl", failures)
            candidate = baseline
            editor_result = None
            accepted = False
            acceptance_reason = "baseline_only"
            if checkpoint:
                weights.load_checkpoint(checkpoint.resolve())
                self.backend.reload_weights(weights.revision)
                candidate = self._evaluate(dataset, cases)
                acceptance_reason = "external_checkpoint_evaluation"
            elif edit:
                targets = [r for r in failures if r["case_id"] in accessible_ids][
                    : config.editor.max_failure_cases
                ]
                if targets:
                    attribution = self.attribution or provider_from_config(config.attribution)
                    lookup = {c.case_id: c for c in cases}
                    from .evaluation import Generation

                    artifacts = [
                        attribution.analyze(lookup[r["case_id"]], Generation(**r["generation"]))
                        for r in targets
                    ]
                    for index, artifact in enumerate(artifacts):
                        if artifact.graph_file:
                            source = Path(artifact.graph_file)
                            digest = file_hash(source)
                            if artifact.graph_sha256 and artifact.graph_sha256 != digest:
                                raise RuntimeError("Attribution graph changed before copying")
                            destination = run_dir / "attribution_files" / f"{index}-{digest}.json"
                            destination.parent.mkdir(exist_ok=True)
                            shutil.copyfile(source, destination)
                            if file_hash(destination) != digest:
                                raise RuntimeError("Attribution graph copy checksum mismatch")
                            artifacts[index] = replace(
                                artifact, graph_file=str(destination), graph_sha256=digest
                            )
                    write_json(run_dir / "attributions.json", [a.to_dict() for a in artifacts])
                    tools = tool_class(
                        weights,
                        self.backend,
                        self.evaluator,
                        dataset,
                        accessible_ids,
                        baseline,
                        config.editor,
                        attributions=artifacts,
                    )
                    content = user_content(
                        self.backend.identity,
                        targets,
                        accessible_ids,
                        artifacts,
                        {
                            **tools.budget_status(),
                            "max_rounds": config.editor.max_rounds,
                            "require_no_regressions": config.acceptance.require_no_regressions,
                        },
                        config.attribution.include_images,
                    )
                    editor = self.editor or OpenAIEditor(config.editor)
                    try:
                        editor_result = editor.run(
                            content, tools, run_dir / "agent.jsonl"
                        ).to_dict()
                        if config.editor.prompt_template == "mechanism_v1":
                            editor_result["finalization"] = tools.finalize(editor_result["status"])
                    finally:
                        if hasattr(tools, "close"):
                            tools.close()
                    dataset.assert_unchanged()
                    self.backend.reload_weights(weights.revision)
                    candidate = self._evaluate(dataset, cases)
                    before_accessible = [r for r in baseline if r["case_id"] in accessible_ids]
                    after_accessible = [r for r in candidate if r["case_id"] in accessible_ids]
                    comparison = paired_comparison(before_accessible, after_accessible)
                    accepted = comparison["net_fixed"] > 0 and (
                        not config.acceptance.require_no_regressions
                        or not comparison["regressed_case_ids"]
                    )
                    acceptance_reason = "improved" if accepted else "no_gain_or_regression"
                else:
                    acceptance_reason = "no_accessible_failures"
            weights.checkpoint("candidate")
            write_jsonl(run_dir / "candidate.jsonl", candidate)
            if edit and not accepted:
                weights.reset()
                self.backend.reload_weights(weights.revision)
                final = baseline
            else:
                final = candidate
            weights.checkpoint("final")
            write_jsonl(run_dir / "final.jsonl", final)
            if config.acceptance.export_full_model:
                self.backend.export(run_dir / "model")
            dataset.assert_unchanged()
            summary = {
                "run_dir": str(run_dir),
                "evaluator": self.evaluator.name,
                "accepted": accepted,
                "acceptance_reason": acceptance_reason,
                "baseline": metrics(baseline),
                "candidate": metrics(candidate),
                "final": metrics(final),
                "candidate_comparison": paired_comparison(baseline, candidate),
                "final_comparison": paired_comparison(baseline, final),
                "accessible_comparison": paired_comparison(
                    [r for r in baseline if r["case_id"] in accessible_ids],
                    [r for r in final if r["case_id"] in accessible_ids],
                ),
                "holdout_comparison": paired_comparison(
                    [r for r in baseline if r["case_id"] in holdout_ids],
                    [r for r in final if r["case_id"] in holdout_ids],
                ),
                "editor": editor_result,
                "edited_weights": weights.changed_names(),
                "generalization_note": (
                    "Accessible-case scores measure repair on exposed data, not generalization. "
                    "Holdouts, if configured, are never used by the editor or acceptance gate."
                ),
            }
            write_json(run_dir / "summary.json", summary)
            manifest.update(
                status="completed",
                evaluator=self.evaluator.name,
                generation=asdict(config.generation),
            )
            write_json(run_dir / "manifest.json", manifest)
            return summary
        except Exception as error:
            if weights is not None:
                weights.reset()
                self.backend.reload_weights(weights.revision)
            manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
            write_json(run_dir / "manifest.json", manifest)
            raise
