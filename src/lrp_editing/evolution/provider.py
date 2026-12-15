import json
import time
from dataclasses import replace

from autosaddler.v2.core.domain import ArtifactRef, Cost
from autosaddler.v2.prompting.models import (
    SessionResult,
    ToolCall,
    Usage,
    session_output_validation_error,
)

from ..agent import OpenAIEditor
from ..data import Dataset
from ..editor_policy import experiment_tools
from ..prompts import user_content
from .runtime import editing_system_prompt
from .settings import json_text
from .space import EvolutionWeightStore


class CountedBackend:
    def __init__(self, backend, deadline):
        self.backend, self.deadline = backend, deadline
        self.rollouts = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def _count(self, count):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Optimizer session deadline exceeded")
        self.rollouts += count

    def generate(self, cases):
        self._count(len(cases))
        return self.backend.generate(cases)

    def activations(self, *args, **kwargs):
        self._count(1)
        return self.backend.activations(*args, **kwargs)

    def probe_context(self, *args, **kwargs):
        self._count(1)
        return self.backend.probe_context(*args, **kwargs)

    def diagnose_contexts(self, cases, contexts, modules, layers):
        self._count(len(contexts))
        return self.backend.diagnose_contexts(cases, contexts, modules, layers)


class SubmissionTools:
    def __init__(self, schema, validator=None):
        self.schema, self.validator = schema, validator
        self.output = None
        self.submitted = False
        self.submission_reason = ""
        self.tool_calls = self.forward_passes = 0
        self.schemas = [
            {
                "type": "function",
                "function": {
                    "name": "submit_result",
                    "description": "Submit the final structured evolution or reflection decision.",
                    "parameters": schema,
                },
            }
        ]

    def dispatch(self, name, arguments):
        self.tool_calls += 1
        try:
            if name != "submit_result" or not isinstance(arguments, dict):
                raise ValueError("Submit a structured result")
            failure = session_output_validation_error(self.schema, arguments)
            if failure:
                raise ValueError(failure)
            if self.validator:
                self.validator(arguments)
            self.output = arguments
            self.submitted = True
            self.submission_reason = "Validated structured result submitted."
            return {"ok": True}
        except (ValueError, KeyError, TypeError) as error:
            return {"ok": False, "error": str(error)}


class AstraProvider:
    """Uses the existing tool-only editor transport, never an unrestricted shell agent."""

    def __init__(self, host, client=None):
        self.host, self.client = host, client

    async def run(self, request):
        from contextlib import ExitStack

        host = self.host
        development_gate = getattr(host.settings, "require_development_improvement", False)
        protection_gate = getattr(host.settings, "require_training_protection", False)
        history_only = getattr(host.settings, "history_only_acceptance", False)
        history_allowance = getattr(host.settings, "training_protection_max_failures", 0)
        regression = getattr(host.settings, "development_max_prompt_regression", None)
        dev_requirement = (
            "strictly improve full DEV over the accepted incumbent"
            if regression is None else
            "achieve a complete binary official DEV passed-prompt count at least the current "
            f"accepted incumbent minus {regression}"
        )
        context = json.loads(request.spec.workspace_files["session_context.json"])
        if request.spec.kind == "evolve" and len(context["candidate_ids"]) == 1:
            value = {
                "schema_version": "autosaddler-evolution/v1",
                "parent_ids": context["candidate_ids"],
                "component_sources": {},
                "rationale": "Only one accepted parent exists; no model selection call is needed.",
            }
            return SessionResult("completed", value, json_text(value), (), (), Cost())
        started = time.monotonic()
        deadline = started + request.timeout_seconds
        if host.settings.online_attribution is not None:
            from .deadline import MutableDeadline
            deadline = MutableDeadline(deadline)
        usage, calls = [], []
        counted = CountedBackend(host.backend, deadline)
        session_weights = tools = None
        repair = repair_budget = None
        rollback_id = host.seed_id
        if protection_gate:
            from autosaddler.v2.core.run_state import RunState

            rollback_id = (RunState.replay(host.store.events()).current_accepted_candidate_id
                           or host.seed_id)
        routes = ExitStack()
        shared_preparing = False

        def observe(response):
            raw = getattr(response, "usage", None)
            raw = raw.model_dump(exclude_none=True) if raw is not None else {}
            inputs = raw.get("input_tokens", raw.get("prompt_tokens", 0))
            outputs = raw.get("output_tokens", raw.get("completion_tokens", 0))
            details = raw.get("input_tokens_details", raw.get("prompt_tokens_details", {})) or {}
            output_details = (
                raw.get("output_tokens_details", raw.get("completion_tokens_details", {})) or {}
            )
            entry = Usage(
                input_tokens=inputs,
                output_tokens=outputs,
                cached_input_tokens=details.get("cached_tokens", 0),
                reasoning_tokens=output_details.get("reasoning_tokens", 0),
                model=getattr(response, "model", None) or host.config.editor.model,
                role=f"optimizer.{request.spec.kind}",
                usage_incomplete=not bool(raw),
                input_token_semantics="includes_cached_tokens",
                configured_settings={"model": host.config.editor.model},
                provider_metadata={"response_id": getattr(response, "id", None)},
            )
            usage.append(entry)
            if request.usage_observer:
                request.usage_observer(entry)
            if hasattr(response, "output"):
                tool_values = [
                    (item.name, item.arguments)
                    for item in response.output
                    if getattr(item, "type", None) == "function_call"
                ]
            else:
                tool_values = [
                    (item.function.name, item.function.arguments)
                    for choice in response.choices
                    for item in (choice.message.tool_calls or [])
                ]
            for name, arguments in tool_values:
                try:
                    value = json.loads(arguments)
                except (ValueError, TypeError):
                    value = {"raw": arguments}
                if not isinstance(value, dict):
                    value = {"raw": arguments}
                calls.append(ToolCall(name, value))

        trace = (request.trace_dir or request.workspace / "trace") / "agent.jsonl"
        trace.parent.mkdir(parents=True, exist_ok=True)
        try:
            config = host.config.editor
            if request.spec.kind == "diagnose_patch":
                shared_preparing = getattr(host.config.model, "shared_lrp", False)
                tool_class = experiment_tools(config)
                parent_id = context["candidate_ids"][0]
                if protection_gate:
                    frozen = context.get("repair_transaction")
                    if (not frozen or frozen["working_parent_candidate_id"] != parent_id
                            or frozen["target_case_ids"] != context["train_case_ids"]
                            or frozen["iteration"] != context["iteration"]):
                        raise ValueError("Diagnosis must match the frozen repair transaction")
                    host.space.components(frozen["incumbent_candidate_id"])
                    rollback_id = frozen["incumbent_candidate_id"]
                host.space.checkout(parent_id)
                evidence = host.read_artifact(ArtifactRef(**context["evidence"]))
                rows = evidence["records"]
                case_ids = context["train_case_ids"]
                if (
                    evidence["candidate_id"] != parent_id
                    or [row["case_id"] for row in rows] != case_ids
                    or not set(case_ids) <= set(host.manifest["splits"]["train"])
                ):
                    raise ValueError("Diagnosis evidence must match the selected parent and batch")
                session_weights = EvolutionWeightStore(
                    host.backend.model,
                    host.backend.identity,
                    request.workspace / "editing",
                    host.config.weights,
                )
                if protection_gate:
                    from .repair import RepairContext
                    from .repair_budget import RepairBudget

                    repair = RepairContext(host, frozen, session_weights, counted, routes, deadline)
                    repair_budget = RepairBudget(
                        repair.root / "budget.json", repair.identity | {
                            "transaction_id": frozen["transaction_id"]},
                        {"tool": config.max_tool_calls, "forward": config.max_forward_passes,
                         "round": config.max_rounds,
                         "write": host.settings.repair_max_weight_writes,
                         "active_seconds": request.timeout_seconds},
                    )
                    deadline = repair_budget.begin_attempt(request.session_id)
                    repair.deadline, repair.budget = deadline, repair_budget
                    counted.deadline = deadline
                attribution_started = time.monotonic()
                if shared_preparing:
                    import hashlib
                    from dataclasses import asdict

                    from .generation_routing import editing_baseline
                    from .lrp_measurements import record_editing_attribution

                    if repair_budget is not None:
                        repair_budget.charge("forward")
                    baseline = routes.enter_context(editing_baseline(host, rows, counted))
                    rows = baseline["records"]
                    key = hashlib.sha256(request.session_id.encode()).hexdigest()
                    baseline_ref = host.store.write_json(
                        "search_baselines/" + key + ".json",
                        {"candidate_id": parent_id, **baseline}, kind="editing-search-baseline",
                    )
                if repair is not None and repair.state["force_official_search"]:
                    repair.enable_official_search()
                    rows = repair._generate(case_ids)
                    if shared_preparing:
                        baseline = {**baseline, "records": rows, "route": "vllm",
                                    "fallback_reason": "Persisted official-decoder repair route"}
                        baseline_ref = host.store.write_json(
                            "search_baselines/" + key + "-official-repair.json",
                            {"candidate_id": parent_id, **baseline},
                            kind="editing-search-baseline",
                        )
                if repair is not None:
                    attribution_started = time.monotonic()
                    try:
                        attributions = host.attributions(parent_id, rows)
                    finally:
                        # Only actual attribution time is excluded in repair mode.
                        deadline.extend(time.monotonic() - attribution_started)
                else:
                    attributions = host.attributions(parent_id, rows)
                if shared_preparing:
                    record_editing_attribution(
                        host, parent_id, rows, attributions, iteration=context["iteration"],
                        operation_id=f"{host.store.run_id}:iteration:{context['iteration']}:train-before",
                        official_rows=baseline["official_records"],
                        search_backend=baseline["route"],
                        baseline_ref=asdict(baseline_ref),
                    )
                    shared_preparing = False
                if repair is None and hasattr(deadline, "extend"):
                    # Preserve the existing exclusion for initial attribution preparation.
                    deadline.extend(time.monotonic() - attribution_started)
                if repair is not None:
                    extra = [key for key in repair.active_case_ids if key not in case_ids]
                    if extra:
                        extra_rows, extra_anchors = repair.parent_evidence(extra)
                        rows = [*rows, *extra_rows]
                        attributions = [*attributions, *extra_anchors]
                    case_ids = repair.active_case_ids
                training_dataset = Dataset(
                    host.dataset.select(case_ids), host.dataset.source, host.dataset.fingerprint
                )
                edited_attribution = None
                if host.settings.online_attribution is not None:
                    from .edited_attribution import EditedAttribution

                    edited_attribution = EditedAttribution(
                        host._online_attribution, session_weights, parent_id, attributions,
                        credit_overhead=deadline.extend,
                        measurement_namespace=str(request.workspace),
                    )
                    counted.deadline = deadline
                tools = tool_class(
                    session_weights,
                    counted,
                    host.evaluator,
                    training_dataset,
                    case_ids,
                    rows,
                    config,
                    attributions,
                    edited_attribution=edited_attribution,
                    **({"require_development_improvement": True} if development_gate else {}),
                    **({"repair_context": repair, "repair_budget": repair_budget}
                       if repair is not None else {}),
                )
                content = user_content(
                    host.backend.identity,
                    [r for r in rows if not r["score"]["strict_prompt"]],
                    case_ids,
                    attributions,
                    tools.budget_status(),
                    False,
                    **({"acceptance": (
                        ("The same weights must pass the new target and fail at most "
                         f"{history_allowance} case(s) in the entire frozen historical TRAIN "
                         "pool. This counts all current historical failures, not only new "
                         "regressions. All discovered counterexamples remain in the pool "
                         "and active repair union. No DEV gate or partial-best fallback."
                         if history_only else
                         "The same weights must pass the new target and every frozen protected "
                         f"TRAIN case, then {dev_requirement}. "
                         "All discovered counterexamples remain mandatory; no partial best.")
                    )} if repair is not None else {}),
                )
                content.append(
                    {
                        "type": "text",
                        "text": request.spec.task_prompt + "\n" + json_text(context),
                    }
                )
                prompt = editing_system_prompt(
                    host.config,
                    online=host.settings.online_attribution is not None,
                    require_development_improvement=development_gate,
                    require_training_protection=protection_gate,
                    development_max_prompt_regression=regression,
                    **({"history_only_acceptance": True,
                        "training_protection_max_failures": history_allowance}
                       if history_only else {}),
                )
            else:
                validator = None
                if request.spec.kind == "evolve":

                    def validator(value):
                        host.space.validate_selection(value, context["candidate_ids"])

                tools = SubmissionTools(request.spec.output_schema, validator)
                config = replace(config, max_tool_calls=3, max_rounds=4)
                content = [
                    {
                        "type": "text",
                        "text": request.spec.task_prompt + "\n" + json_text(context),
                    }
                ]
                prompt = request.spec.system_context
            if host.settings.editor_transport == "copilot":
                from .copilot_editor import run_copilot

                result = await run_copilot(
                    config,
                    content,
                    tools,
                    trace,
                    prompt,
                    deadline,
                    usage,
                    calls,
                    request.usage_observer,
                )
            else:
                editor = OpenAIEditor(config, self.client)
                result = editor.run(
                    content,
                    tools,
                    trace,
                    prompt_override=prompt,
                    deadline=deadline,
                    on_response=observe,
                )
                self.client = editor.client
            if request.spec.kind == "diagnose_patch" and (
                config.research_protocol or config.prompt_template == "mechanism_v1"
            ):
                from ..io import append_jsonl

                choice = tools.finalize(result.status)
                append_jsonl(trace, {"event": "candidate_finalized", **choice})
            elif result.status in ("timeout", "incomplete_response"):
                raise TimeoutError(f"Editor session did not finish: {result.status}")
            if request.spec.kind == "diagnose_patch":
                host.space.absorb_session_originals(session_weights)
                parent = host.space.components(parent_id)
                changed = host.space.capture()
                if edited_attribution is not None:
                    edited_attribution.require_measured(changed)
                value = {
                    "schema_version": "autosaddler-diagnosis-patch/v1",
                    "updates": {
                        name: digest for name, digest in changed.items() if digest != parent[name]
                    },
                    "diagnosis": result.summary or f"Editor stopped with status {result.status}.",
                }
            else:
                value = tools.output
                if value is None:
                    raise ValueError("Optimizer did not submit a valid structured result")
            return SessionResult(
                "completed",
                value,
                result.summary or json_text(value),
                tuple(calls),
                tuple(usage),
                Cost(
                    rollouts=counted.rollouts, sessions=1, wall_seconds=time.monotonic() - started
                ),
            )
        except Exception as error:
            if repair is not None:
                from .repair_budget import RepairBudgetExceeded

                if isinstance(error, (RepairBudgetExceeded, TimeoutError)):
                    repair.certificate = None
                    repair.state["outcome"] = "unresolved_budget_exhausted"
                    repair.state["reason"] = str(error)
                    repair._save()
                    value = {"schema_version": "autosaddler-diagnosis-patch/v1",
                             "updates": {},
                             "diagnosis": "Shared repair budget exhausted; keep incumbent. "
                                          + str(error)}
                    return SessionResult(
                        "completed", value, json_text(value), tuple(calls), tuple(usage),
                        Cost(rollouts=counted.rollouts, sessions=1,
                             wall_seconds=time.monotonic() - started),
                    )
            if shared_preparing:
                from autosaddler.v2.core.domain import FatalSessionError

                raise FatalSessionError(
                    f"Shared search baseline preparation failed: {type(error).__name__}: {error}"
                ) from error
            return SessionResult(
                "timeout" if isinstance(error, TimeoutError) else "failed",
                None,
                "",
                tuple(calls),
                tuple(usage),
                Cost(
                    rollouts=counted.rollouts, sessions=1, wall_seconds=time.monotonic() - started
                ),
                error=f"{type(error).__name__}: {error}",
            )
        finally:
            try:
                if tools is not None and hasattr(tools, "close"):
                    tools.close()
            finally:
                try:
                    try:
                        if session_weights is not None:
                            host.space.absorb_session_originals(session_weights)
                    finally:
                        host.space.checkout(rollback_id)
                finally:
                    try:
                        routes.close()
                    finally:
                        if repair_budget is not None:
                            repair_budget.finish_attempt()
