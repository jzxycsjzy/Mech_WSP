from contextlib import nullcontext
from pathlib import Path

from .attribution import Attribution
from .backends import Backend
from .config import EditorConfig
from .data import Dataset
from .evaluation import Evaluator, metrics, paired_comparison, record
from .io import file_hash
from .weights import WeightStore


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


STRING = {"type": "string"}
INTEGER = {"type": "integer"}
NUMBER = {"type": "number"}
VECTOR = {"type": "array", "items": NUMBER}
SELECTION = {
    "type": "array",
    "description": "One half-open [start, stop] interval per dimension, or omit for whole tensor.",
    "items": {"type": "array", "items": INTEGER, "minItems": 2, "maxItems": 2},
}
TOOLS = [
    _function(
        "list_weights",
        "List canonical parameter names and shapes, with pagination.",
        {"contains": STRING, "offset": INTEGER, "limit": INTEGER},
        [],
    ),
    _function(
        "inspect_weight",
        "Inspect bounded sample statistics and aliases.",
        {"name": STRING},
        ["name"],
    ),
    _function(
        "read_weight",
        "Read a bounded tensor slice; original=true reads baseline values.",
        {"name": STRING, "selection": SELECTION, "original": {"type": "boolean"}},
        ["name"],
    ),
    _function(
        "edit_weight",
        "Set, add to or scale a bounded tensor slice. Names/shapes/dtypes stay fixed.",
        {
            "name": STRING,
            "operation": {"type": "string", "enum": ["set", "add", "scale"]},
            "values": {
                "description": "A finite scalar or a nested array matching the selected shape.",
                "anyOf": [NUMBER, {"type": "array", "items": {}}],
            },
            "selection": SELECTION,
            "reason": STRING,
        },
        ["name", "operation", "values", "reason"],
    ),
    _function(
        "project_out",
        "Apply W[:,C] -= strength * u * (u.T @ W[:,C]), normalizing direction u.",
        {
            "name": STRING,
            "direction": VECTOR,
            "columns": {"type": "array", "items": INTEGER},
            "strength": NUMBER,
            "reason": STRING,
        },
        ["name", "direction", "columns", "strength", "reason"],
    ),
    _function(
        "rank_one_update",
        "Add strength * outer(left, right) to a matrix slice.",
        {
            "name": STRING,
            "left": VECTOR,
            "right": VECTOR,
            "strength": NUMBER,
            "selection": SELECTION,
            "reason": STRING,
        },
        ["name", "left", "right", "strength", "reason"],
    ),
    _function(
        "reset_weights", "Restore one parameter or all baseline weights.", {"name": STRING}, []
    ),
    _function(
        "save_checkpoint",
        "Save current edits under a NEW checkpoint ID.",
        {"checkpoint_id": STRING},
        ["checkpoint_id"],
    ),
    _function(
        "restore_checkpoint",
        "Restore a checkpoint from this run only.",
        {"checkpoint_id": STRING},
        ["checkpoint_id"],
    ),
    _function("reload_weights", "Synchronize current parameter revision with inference.", {}, []),
    _function(
        "resolve_tokens",
        "Resolve literal token text using the target tokenizer; preserve whitespace. "
        "Do not trust token IDs in old annotations.",
        {"texts": {"type": "array", "items": STRING, "minItems": 1, "maxItems": 32}},
        ["texts"],
    ),
    _function(
        "get_case",
        "Read an accessible, immutable case and its baseline response.",
        {"case_id": STRING},
        ["case_id"],
    ),
    _function(
        "evaluate_cases",
        "Generate and grade fixed cases; both returns a paired original/edited comparison.",
        {
            "case_ids": {"type": "array", "items": STRING, "minItems": 1},
            "variant": {"type": "string", "enum": ["original", "edited", "both"]},
        },
        ["case_ids", "variant"],
    ),
    _function(
        "inspect_activations",
        "Read last-prompt-token hidden vectors. Layer 0 is embedding output. Costs one pass.",
        {"case_id": STRING, "layers": {"type": "array", "items": INTEGER, "minItems": 1}},
        ["case_id", "layers"],
    ),
    _function("budget_status", "Report remaining tool and forward-pass budgets.", {}, []),
    _function(
        "read_attribution_file",
        "Read the preserved attribution JSON (raw graph or selected packet) in exact pages. "
        "Offsets start at zero; follow next_offset until eof. "
        "Only supplied case files are readable.",
        {"case_id": STRING, "offset": INTEGER, "limit": INTEGER},
        ["case_id"],
    ),
]

CONTEXT_PROBE_TOOL = _function(
    "probe_context",
    "Inspect projection inputs/outputs and next-token logits at a token-boundary prefix "
    "of the ORIGINAL response. Never supplies arbitrary text. Costs one forward attempt. "
    "At most 512 context tokens and 16384 activation values. Disabled unless configured.",
    {
        "case_id": STRING,
        "prefix_characters": INTEGER,
        "modules": {"type": "array", "items": STRING, "minItems": 1, "maxItems": 4},
        "variant": {"type": "string", "enum": ["original", "edited"]},
        "token_texts": {"type": "array", "items": STRING, "maxItems": 16},
        "prefix_key": {"type": "boolean"},
    },
    ["case_id", "prefix_characters", "modules"],
)


class EditingTools:
    def __init__(
        self,
        weights: WeightStore,
        backend: Backend,
        evaluator: Evaluator,
        dataset: Dataset,
        accessible_ids: list[str],
        baseline: list[dict],
        limits: EditorConfig,
        attributions: list[Attribution] | None = None,
        edited_attribution=None,
        repair_budget=None,
    ):
        self.weights = weights
        self.backend = backend
        self.evaluator = evaluator
        self.dataset = dataset
        self.accessible_ids = frozenset(accessible_ids)
        self.baseline = {r["case_id"]: r for r in baseline if r["case_id"] in self.accessible_ids}
        self.limits = limits
        self.edited_attribution = edited_attribution
        self.repair_budget = repair_budget
        self._graph_revisions = dict.fromkeys(self.accessible_ids, weights.revision)
        self.forward_passes = 0
        self.tool_calls = 0
        self.attribution_files = {
            item.case_id: (Path(item.graph_file), item.graph_sha256)
            for item in attributions or []
            if item.graph_file and item.case_id in self.accessible_ids
        }
        self.functions = {
            "list_weights": weights.list_weights,
            "inspect_weight": weights.inspect_weight,
            "read_weight": weights.read_weight,
            "edit_weight": weights.edit_weight,
            "project_out": weights.project_out,
            "rank_one_update": weights.rank_one_update,
            "reset_weights": weights.reset,
            "save_checkpoint": self.save_checkpoint,
            "restore_checkpoint": weights.restore,
            "reload_weights": self.reload_weights,
            "resolve_tokens": self.resolve_tokens,
            "get_case": self.get_case,
            "evaluate_cases": self.evaluate_cases,
            "inspect_activations": self.inspect_activations,
            "budget_status": self.budget_status,
            "read_attribution_file": self.read_attribution_file,
        }
        self.schemas = list(TOOLS)
        if edited_attribution is not None or any(
            isinstance(item.graph, dict)
            and item.graph.get("schema") == "debug-xai.residual-token-dense-graph.v1"
            for item in attributions or []
        ):
            self.functions["inspect_attribution"] = self.inspect_attribution
            self.schemas.append(
                _function(
                    "inspect_attribution",
                    "Inspect current-parent full-graph layer summaries, nodes, or upstream edges. "
                    "incoming sorts by absolute weight; edges pages every edge, including zeros. "
                    "Online editing: after evaluating edited weights, this queries the graph "
                    "for that measured revision. Otherwise graphs describe the supplied parent.",
                    {
                        "case_id": STRING,
                        "view": {
                            "type": "string",
                            "enum": ["summary", "nodes", "incoming", "edges"],
                        },
                        "node_id": STRING,
                        "stage": STRING,
                        "offset": INTEGER,
                        "limit": INTEGER,
                    },
                    ["case_id"],
                )
            )
        if limits.context_probes:
            self.functions["probe_context"] = self.probe_context
            self.schemas.append(CONTEXT_PROBE_TOOL)

    def budget_status(self) -> dict:
        return {
            "remaining_tool_calls": (self.repair_budget.remaining("tool")
                                     if self.repair_budget is not None
                                     else self.limits.max_tool_calls - self.tool_calls),
            "remaining_forward_passes": (self.repair_budget.remaining("forward")
                                         if self.repair_budget is not None
                                         else self.limits.max_forward_passes - self.forward_passes),
            "max_cases_per_pass": self.limits.max_cases_per_pass,
        }

    def dispatch(self, name: str, arguments: dict) -> dict:
        self.dataset.assert_unchanged()
        if self.repair_budget is not None:
            self.repair_budget.charge("tool")
        elif self.tool_calls >= self.limits.max_tool_calls:
            return {"ok": False, "error": "Tool-call budget exhausted"}
        self.tool_calls += 1
        try:
            if name not in self.functions:
                raise ValueError(f"Unknown tool: {name}")
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            result = self.functions[name](**arguments)
            return {"ok": True, "result": result}
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            FileExistsError,
            FileNotFoundError,
            TimeoutError,
        ) as error:
            return {"ok": False, "error": str(error)}
        finally:
            self.dataset.assert_unchanged()

    def save_checkpoint(self, checkpoint_id: str) -> dict:
        if checkpoint_id in ("baseline", "candidate", "final"):
            raise ValueError("Checkpoint ID is reserved by the pipeline")
        return self.weights.checkpoint(checkpoint_id)

    def reload_weights(self) -> dict:
        return self.backend.reload_weights(self.weights.revision)

    def resolve_tokens(self, texts: list[str]) -> dict:
        if not hasattr(self.backend, "resolve_tokens"):
            raise ValueError("This backend does not expose a tokenizer")
        return self.backend.resolve_tokens(texts)

    def inspect_attribution(
        self, case_id: str, view="summary", node_id=None, stage=None, offset=0, limit=12
    ) -> dict:
        from .graph_access import inspect_graph

        self._cases([case_id])
        self._require_current_graph(case_id)
        if case_id not in self.attribution_files:
            raise ValueError("No current-parent attribution graph supplied for this case")
        path, digest = self.attribution_files[case_id]
        if file_hash(path) != digest:
            raise ValueError("Attribution graph changed after it was supplied")
        result = inspect_graph(
            path, view=view, node_id=node_id, stage=stage, offset=offset, limit=limit,
            ensure_transition=getattr(self.edited_attribution, "ensure_transition", None),
        )
        if self.edited_attribution is not None:
            result.update(
                applies_to="current evaluated weights", weight_revision=self.weights.revision
            )
        return result

    def _require_current_graph(self, case_id):
        if (
            self.edited_attribution is not None
            and self._graph_revisions.get(case_id) != self.weights.revision
        ):
            raise ValueError(
                "Weights changed: evaluate with variant='edited' before reading attribution"
            )

    def read_attribution_file(self, case_id: str, offset: int = 0, limit: int = 32768) -> dict:
        self._cases([case_id])
        self._require_current_graph(case_id)
        if case_id not in self.attribution_files:
            raise ValueError("No attribution file supplied for this case")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative character index")
        if type(limit) is not int or not 1 <= limit <= 65536:
            raise ValueError("limit must be 1..65536 characters")
        path, digest = self.attribution_files[case_id]
        if file_hash(path) != digest:
            raise RuntimeError("Attribution file changed after it was supplied")
        text = path.read_text(encoding="utf-8")
        if offset > len(text):
            raise ValueError("offset exceeds file length")
        end = min(offset + limit, len(text))
        return {
            "case_id": case_id,
            "filename": path.name,
            "sha256": digest,
            "total_characters": len(text),
            "offset": offset,
            "next_offset": end,
            "eof": end == len(text),
            "content": text[offset:end],
        }

    def _cases(self, ids: list[str]):
        if not ids or len(ids) > self.limits.max_cases_per_pass:
            raise ValueError("Case batch is empty or exceeds max_cases_per_pass")
        if not set(ids) <= self.accessible_ids:
            raise ValueError("Only accessible case IDs may be used; holdouts are private")
        return self.dataset.select(ids)

    def get_case(self, case_id: str) -> dict:
        self._cases([case_id])
        return self.baseline[case_id]

    def ensure_cases(self, cases, parent_records):
        """Extend a host-authorized dataset without changing its source fingerprint."""
        existing = {case.case_id: case for case in self.dataset.cases}
        existing.update({case.case_id: case for case in cases})
        self.dataset = Dataset(tuple(existing.values()), self.dataset.source,
                               self.dataset.fingerprint)
        self.accessible_ids = self.accessible_ids | {case.case_id for case in cases}
        self.baseline.update({row["case_id"]: row for row in parent_records})

    def _check_budget(self, cost: int) -> None:
        if self.repair_budget is not None:
            # Reserve before inference, including failed/interrupted attempts. The
            # same ledger also includes the host's official protection forwards.
            self.repair_budget.charge("forward", cost)
        elif self.forward_passes + cost > self.limits.max_forward_passes:
            raise ValueError("Forward-pass budget exhausted")

    def evaluate_cases(self, case_ids: list[str], variant: str) -> dict:
        cases = self._cases(case_ids)
        if variant not in ("original", "edited", "both"):
            raise ValueError("variant must be original, edited or both")
        self._check_budget(2 if variant == "both" else 1)
        results = {}
        variants = ("original", "edited") if variant == "both" else (variant,)
        for current in variants:
            context = self.weights.original_weights() if current == "original" else nullcontext()
            try:
                with context:
                    self.backend.reload_weights(self.weights.revision)
                    generations = self.backend.generate(cases)
                    if len(generations) != len(cases):
                        raise ValueError("Backend returned the wrong number of generations")
                    self.forward_passes += 1
                    records = [
                        record(case, gen, self.evaluator.score(case, gen.response))
                        for case, gen in zip(cases, generations, strict=True)
                    ]
            finally:
                self.backend.reload_weights(self.weights.revision)
            results[current] = {"metrics": metrics(records), "records": records}
            if current == "edited" and self.edited_attribution is not None:
                details, files = self.edited_attribution.refresh(records)
                for case_id in case_ids:
                    self.attribution_files.pop(case_id, None)
                    self._graph_revisions[case_id] = self.weights.revision
                self.attribution_files.update(files)
                results[current]["attribution"] = details
        if variant == "both":
            results["comparison"] = paired_comparison(
                results["original"]["records"], results["edited"]["records"]
            )
        return results

    def inspect_activations(self, case_id: str, layers: list[int]) -> dict:
        case = self._cases([case_id])[0]
        self._check_budget(1)
        self.reload_weights()
        result = self.backend.activations(case, layers)
        self.forward_passes += 1
        return result

    def probe_context(
        self,
        case_id: str,
        prefix_characters: int,
        modules: list[str],
        variant: str = "original",
        token_texts: list[str] | None = None,
        prefix_key: bool = False,
    ) -> dict:
        if not self.limits.context_probes:
            raise ValueError("Context probes are disabled")
        case = self._cases([case_id])[0]
        response = self.baseline[case_id]["generation"]["raw_response"]
        if type(prefix_characters) is not int or not 0 <= prefix_characters <= len(response):
            raise ValueError("prefix_characters must select a prefix of the original response")
        if variant not in ("original", "edited"):
            raise ValueError("variant must be original or edited")
        if not hasattr(self.backend, "probe_context"):
            raise ValueError("This backend does not support context probes")
        self._check_budget(1)
        context = self.weights.original_weights() if variant == "original" else nullcontext()
        try:
            with context:
                self.reload_weights()
                self.forward_passes += 1
                result = self.backend.probe_context(
                    case, response, prefix_characters, modules, token_texts, prefix_key
                )
        finally:
            self.reload_weights()
        return {
            "variant": variant,
            "weight_revision": 0 if variant == "original" else self.weights.revision,
            **result,
        }
