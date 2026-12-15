import json
from contextlib import nullcontext

from .numeric import NumericWorkspace
from .quality import preservation_issues
from .tools import INTEGER, STRING, EditingTools, _function


class ResearchTools(EditingTools):
    def __init__(self, *args, require_development_improvement=False,
                 repair_context=None, **kwargs):
        self.require_development_improvement = require_development_improvement
        self.repair_context = repair_context
        self.repair_certificate = None
        self._repair_observation_key = None
        self._repair_records = {}
        super().__init__(*args, **kwargs)
        self.workspace = NumericWorkspace(
            self.weights,
            self.baseline,
            self.weights.root / "numerical",
            self.limits.numeric_python,
        )
        self.submitted = False
        self.submission_reason = ""
        self.best = self.verified = None
        self.evaluation_count = self.probe_count = 0
        self.functions.update(
            {
                "python": self.workspace.execute,
                "diagnose_contexts": self.diagnose_contexts,
                "submit_candidate": self.submit_candidate,
            }
        )
        self.schemas += [
            _function(
                "python",
                "Run persistent CPU Python analysis. np, torch, load, load_original, save_edit, "
                "drop_edit, edited, load_probe, load_evaluation, save_note/read_note and "
                "save_array/load_array are available. No filesystem writes, network, GPU, "
                "training, subprocesses or extra target-model inference. Failed blocks roll "
                "back their weight edits. Maximum 120 seconds and 10000 output characters.",
                {"code": STRING},
                ["code"],
            ),
            _function(
                "diagnose_contexts",
                "Teacher-force proposed or recorded continuations of authorized training prompts. "
                "Does not change evaluation inputs. Up to 8 contexts, 4096 tokens each, 8192 "
                "tokens total, 32000000 activation elements. Saves arrays for load_probe(id). "
                "Costs one forward attempt per model variant.",
                {
                    "contexts": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "items": {
                            "type": "object",
                            "properties": {
                                "case_id": STRING,
                                "continuation": STRING,
                            },
                            "required": ["case_id", "continuation"],
                            "additionalProperties": False,
                        },
                    },
                    "modules": {"type": "array", "items": STRING, "maxItems": 8},
                    "layers": {"type": "array", "items": INTEGER, "maxItems": 8},
                    "variant": {"type": "string", "enum": ["original", "edited", "both"]},
                },
                ["contexts", "modules", "layers", "variant"],
            ),
            _function(
                "submit_candidate",
                "Finalize current weights only after a full-batch edited evaluation at the "
                "same revision passes preservation checks. Review the substance of EVERY "
                "answer, not just its automatic grade. To abandon edits, reset_weights "
                "then submit a reason with an empty reviews list.",
                {
                    "reason": STRING,
                    "reviews": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "case_id": STRING,
                                "assessment": STRING,
                            },
                            "required": ["case_id", "assessment"],
                            "additionalProperties": False,
                        },
                    },
                },
                ["reason", "reviews"],
            ),
        ]
        if self.limits.official_checker_only or self.require_development_improvement:
            for item in self.schemas:
                if item['function']['name'] == 'submit_candidate':
                    item['function']['description'] = (
                        'End search. The host selects the best complete-batch official IFEval '
                        'candidate automatically; reviews are optional diagnostic notes and '
                        'cannot veto a higher official score. '
                        + (
                            'Individual mini-batch regressions are allowed. Final acceptance '
                            'requires full-DEV strict improvement over the current accepted '
                            'checkpoint; no full-TRAIN preservation gate applies. '
                            if self.require_development_improvement
                            else 'Full-TRAIN official preservation is checked separately. '
                        )
                        + 'Unmeasured weights cannot be selected.'
                    )
        if self.repair_context is not None:
            for item in self.schemas:
                if item["function"]["name"] == "submit_candidate":
                    item["function"]["description"] = (
                        "End this repair attempt. Evaluate every active TRAIN case at the "
                        "same current weights; satisfying the active constraints invokes the "
                        "official protection guard and submits only if it passes. New "
                        "counterexamples extend the active constraints. Uncertified weights "
                        "cannot be submitted. Reset weights to abandon the attempt."
                    )
                    if getattr(self.repair_context, "history_only", False):
                        item["function"]["description"] += (
                            " The new target must pass. At most "
                            f"{self.repair_context.max_history_failures} historical case(s) "
                            "may fail across the entire frozen historical pool; this is a "
                            "total allowance, never an allowance per edit. No DEV gate applies."
                        )
                    else:
                        item["function"]["description"] += " Every active case must pass."

    def dispatch(self, name, arguments):
        if self.submitted:
            return {"ok": False, "error": "Candidate already finalized"}
        return super().dispatch(name, arguments)

    def _require_current_graph(self, case_id):
        super()._require_current_graph(case_id)
        if (
            "write_dose" in self.functions
            and self.edited_attribution is None
            and self.weights.changed_names()
        ):
            raise ValueError("Static graph describes the original parent, not the current edit")

    def evaluate_cases(self, case_ids, variant):
        before = (self.repair_context.candidate_fingerprint()
                  if self.repair_context is not None else None)
        result = super().evaluate_cases(case_ids, variant)
        self.evaluation_count += 1
        identifier = f"evaluation_{self.evaluation_count}"
        self.workspace.evaluations[identifier] = result.copy()
        self.workspace._json(self.workspace.inputs / f"{identifier}.json", result)
        result["evaluation_id"] = identifier
        if self.repair_context is not None:
            if "edited" in result:
                if self.repair_context.candidate_fingerprint() != before:
                    self._invalidate_repair()
                    raise ValueError("Weights changed during the repair evaluation")
                self._verify_repair(result, before)
            self.workspace.evaluations[identifier] = result.copy()
            self.workspace._json(self.workspace.inputs / f"{identifier}.json", result)
            return result
        if "edited" in result and set(case_ids) == self.accessible_ids:
            rows = result["edited"]["records"]
            original = [self.baseline[row["case_id"]] for row in rows]
            issues = (
                []
                if self.require_development_improvement
                else preservation_issues(
                    original, rows, official_only=self.limits.official_checker_only
                )
            )
            before = sum(row["score"]["strict_prompt"] for row in original)
            after = sum(row["score"]["strict_prompt"] for row in rows)
            if after <= before:
                issues.append("No strict-prompt improvement on the complete mini-batch")
            result["candidate_verification"] = {
                "revision": self.weights.revision,
                "eligible": not issues,
                "issues": issues,
            }
            previous = [item["checkpoint"] for item in (self.verified, self.best) if item]
            self.verified = None
            if not issues and self.weights.changed_names():
                score = (after, sum(sum(row["score"]["strict_instructions"]) for row in rows))
                checkpoint = f"verified_{self.evaluation_count}_{self.weights.revision}"
                self.weights.checkpoint(checkpoint)
                self.verified = {
                    "revision": self.weights.revision,
                    "checkpoint": checkpoint,
                    "score": score,
                    "evaluation_id": identifier,
                }
                if self.best is None or score > self.best["score"]:
                    self.best = self.verified
            retained = {item["checkpoint"] for item in (self.verified, self.best) if item}
            for obsolete in set(previous) - retained:
                path = self.weights._checkpoint_path(obsolete)
                (path / "weights.safetensors").unlink()
                (path / "manifest.json").unlink()
                path.rmdir()
        return result

    def _invalidate_repair(self):
        self.repair_certificate = self.best = self.verified = None
        self._repair_observation_key = None
        self._repair_records = {}

    def _verify_repair(self, result, fingerprint):
        active = frozenset(self.repair_context.active_case_ids)
        if not active or active != self.accessible_ids:
            self._invalidate_repair()
            raise ValueError("Repair active cases are not fully exposed")
        key = (fingerprint, active)
        if key != self._repair_observation_key:
            self._invalidate_repair()
            self._repair_observation_key = key
        self._repair_records.update({row["case_id"]: row
                                     for row in result["edited"]["records"]})
        complete = set(self._repair_records) == active
        passed = complete and all(row["score"]["strict_prompt"]
                                  for row in self._repair_records.values())
        accepts = getattr(self.repair_context, "accepts_records", None)
        within_allowance = complete and (
            accepts(list(self._repair_records.values()), active) if accepts else passed
        )
        result["candidate_verification"] = {
            "candidate_fingerprint": fingerprint,
            "active_case_ids": list(self.repair_context.active_case_ids),
            "evaluated_case_ids": sorted(self._repair_records),
            "eligible": False, "active_all_pass": passed,
            "active_within_allowance": within_allowance,
        }
        if not within_allowance:
            return
        records = [self._repair_records[key] for key in self.repair_context.active_case_ids]
        # Fail closed before entering host work: expansion or graph failures cannot
        # leave a selectable snapshot from the old active set.
        self._invalidate_repair()
        guard = self.repair_context.guard_current(self, records)
        result["repair_guard"] = guard
        if not guard.get("accepted"):
            return
        current_active = frozenset(self.repair_context.active_case_ids)
        validate = getattr(self.repair_context, "validate_certificate", None)
        # A complete official guard can discover a tolerated historical failure and
        # certify immediately. Its durable union still grows, but preparing a new
        # graph just to exit cannot strengthen this weight-bound official receipt.
        certified_expansion = (
            getattr(self.repair_context, "history_only", False)
            and active <= current_active and self.accessible_ids <= current_active
            and validate is not None and validate(guard)
        )
        if (self.repair_context.candidate_fingerprint() != fingerprint
                or guard.get("candidate_fingerprint", fingerprint) != fingerprint
                or frozenset(guard["active_case_ids"]) != current_active
                or (not certified_expansion
                    and (current_active != active or current_active != self.accessible_ids))):
            raise ValueError("Repair certification no longer matches weights or active cases")
        self.repair_certificate = {**guard, "candidate_fingerprint": fingerprint,
                                   "active_case_ids": sorted(current_active)}
        self.submitted = True
        self.submission_reason = "Official protection passed at the current repair weights"
        result["candidate_verification"]["eligible"] = True
        result["submitted"] = True

    def _current_repair_certificate(self):
        certificate = self.repair_certificate
        current = bool(certificate and certificate["accepted"]
                       and certificate["candidate_fingerprint"]
                       == self.repair_context.candidate_fingerprint()
                       and set(certificate["active_case_ids"])
                       == set(self.repair_context.active_case_ids)
                       and (set(certificate["active_case_ids"]) == self.accessible_ids
                            or (getattr(self.repair_context, "history_only", False)
                                and self.accessible_ids <= set(certificate["active_case_ids"]))))
        if not current:
            return False
        validate = getattr(self.repair_context, "validate_certificate", None)
        if validate is None:
            return True
        try:
            return bool(validate(certificate))
        except (ValueError, OSError):
            return False

    def ensure_cases(self, cases, parent_records, parent_attributions):
        """Expose host-authorized repair cases with their immutable W0 evidence."""
        if self.repair_context is None:
            raise ValueError("Dynamic case exposure requires an active repair context")
        cases, parent_records, parent_attributions = (list(cases), list(parent_records),
                                                     list(parent_attributions))
        ids = {case.case_id for case in cases}
        if not ids <= set(self.repair_context.active_case_ids):
            raise ValueError("New cases must belong to the authorized active repair set")
        if (len(ids) != len(cases) or {row["case_id"] for row in parent_records} != ids
                or len(parent_records) != len(ids)):
            raise ValueError("Repair cases and parent evidence must have identical coverage")
        lookup = {case.case_id: case for case in cases}
        existing = {case.case_id: case for case in self.dataset.cases}
        for row in parent_records:
            case = lookup[row["case_id"]]
            if row["case_fingerprint"] != case.fingerprint:
                raise ValueError("Repair parent case fingerprint mismatch")
            if case.case_id in existing and existing[case.case_id] != case:
                raise ValueError("Repair case content changed")
            if case.case_id in self.baseline and self.baseline[case.case_id] != row:
                raise ValueError("Original parent baseline cannot be replaced")
        if self.edited_attribution is not None:
            if {anchor.case_id for anchor in parent_attributions} != ids:
                raise ValueError("Every newly exposed case requires a parent graph")
            self.edited_attribution.extend_anchors(parent_attributions)
        elif parent_attributions:
            absent = {"skipped", "unavailable", "unavailable_for_parent", "missing", "mismatched"}
            if ({anchor.case_id for anchor in parent_attributions} != ids
                    or len(parent_attributions) != len(ids)
                    or any(anchor.status not in absent or anchor.graph_file
                           or anchor.graph_sha256 or anchor.graph
                           for anchor in parent_attributions)):
                raise ValueError("Parent graph extension requires edited attribution")
        new_ids = ids - self.accessible_ids
        self._invalidate_repair()
        self.workspace.extend_cases({row["case_id"]: row for row in parent_records})
        super().ensure_cases(cases, parent_records)
        for case_id in new_ids:
            self._graph_revisions[case_id] = None

    def diagnose_contexts(self, contexts, modules, layers, variant):
        if not isinstance(contexts, list) or not contexts:
            raise ValueError("Supply training contexts")
        for item in contexts:
            if not isinstance(item, dict):
                raise ValueError("Contexts must be objects")
            self._cases([item.get("case_id")])
        if variant not in ("original", "edited", "both"):
            raise ValueError("Unknown model variant")
        variants = ("original", "edited") if variant == "both" else (variant,)
        self._check_budget(len(variants))
        cases = {case_id: self.dataset.select([case_id])[0] for case_id in self.accessible_ids}
        results = {}
        for current in variants:
            context = self.weights.original_weights() if current == "original" else nullcontext()
            try:
                with context:
                    self.reload_weights()
                    self.forward_passes += 1
                    result = self.backend.diagnose_contexts(cases, contexts, modules, layers)
                    self.probe_count += 1
                    identifier = f"probe_{self.probe_count}"
                    metadata = self.workspace.add_probe(identifier, result.pop("arrays"))
                    result.update(metadata, probe_id=identifier, variant=current)
                    self.workspace._json(self.workspace.inputs / f"{identifier}.json", result)
                    results[current] = result
            finally:
                self.reload_weights()
        return results

    def submit_candidate(self, reason, reviews):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Explain the final choice")
        if self.repair_context is not None:
            if self.weights.changed_names() and not self._current_repair_certificate():
                raise ValueError("Current repair weights need official certification")
            self.submitted = True
            self.submission_reason = reason
            return {"submitted": True, "reason": reason,
                    "certified": self._current_repair_certificate()}
        if self.limits.official_checker_only or self.require_development_improvement:
            self.submitted = True
            self.submission_reason = reason
            return {"submitted": True, "selection": "host_best_official_checker",
                    "best": self.best, "reason": reason}
        if not self.weights.changed_names():
            if reviews != []:
                raise ValueError("Submit unchanged parent with an empty reviews list")
        else:
            if not self.verified or self.verified["revision"] != self.weights.revision:
                raise ValueError("Current weights need a successful full-batch verification")
            if not self._dose_comparison_complete():
                raise ValueError(
                    "Measure two distinct strengths of the same patch on the full batch, "
                    "including a paired original/edited evaluation, before submission"
                )
            if (
                not isinstance(reviews, list)
                or len(reviews) != len(self.accessible_ids)
                or any(not isinstance(item, dict) for item in reviews)
                or {item.get("case_id") for item in reviews} != self.accessible_ids
                or any(
                    not isinstance(item.get("assessment"), str) or not item["assessment"].strip()
                    for item in reviews
                )
            ):
                raise ValueError("Review every mini-batch answer explicitly")
        self.submitted = True
        self.submission_reason = reason
        return {"submitted": True, "revision": self.weights.revision, "reason": reason}

    def _dose_comparison_complete(self):
        if "write_dose" not in self.functions:
            return True
        from .mechanism import fingerprint

        root = self.weights.root / "formulas"

        def records(name):
            path = root / name
            return (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )

        rows = [r for r in records("measurements.jsonl") if set(r["cases"]) == self.accessible_ids]
        measured = {(r["state"], r["revision"]) for r in rows}
        # A later edited-only repeat must not erase a paired observation at the same revision.
        paired = {(r["state"], r["revision"]) for r in rows if r["variant"] == "both"}
        families = {}
        for w in records("writes.jsonl"):
            key = (w["after"], w["result"]["revision"])
            if key in measured:
                family = families.setdefault((w["patch"], w["parent"], w["delta_sha256"]), [])
                family.append((abs(w["dose"]), w["after"], key in paired))
        confirmed = {"parent"}
        # Stacked formulas must be confirmed at every step, not just at the last matrix.
        for (_, parent, _), trials in families.items():
            if (
                parent in confirmed
                and len({d for d, _, _ in trials}) >= 2
                and len({s for _, s, _ in trials}) >= 2
                and any(p for _, _, p in trials)
            ):
                confirmed.update(s for _, s, _ in trials)
        return fingerprint(self.weights) in confirmed

    def finalize(self, status):
        if self.repair_context is not None:
            if self._current_repair_certificate():
                return {"choice": "repair_certified", "astra_status": status,
                        **self.repair_certificate}
            self._invalidate_repair()
            self.weights.reset()
            self.reload_weights()
            return {"choice": "parent_fallback",
                    "reason": "No current official repair certification"}
        if self.limits.official_checker_only or self.require_development_improvement:
            if self.best:
                self.weights.restore(self.best["checkpoint"])
                self.reload_weights()
                return {"choice": "official_best", "astra_status": status, **self.best}
            self.weights.reset()
            self.reload_weights()
            return {"choice": "parent_fallback", "reason": "No official full-batch improvement"}
        if self.submitted:
            return {"choice": "explicit", "reason": self.submission_reason}
        if status in ("max_rounds", "max_tool_calls", "timeout"):
            if self.best:
                self.weights.restore(self.best["checkpoint"])
                if self._dose_comparison_complete():
                    return {"choice": "verified_fallback", **self.best}
            self.weights.reset()
            return {"choice": "parent_fallback", "reason": "No verified candidate at interruption"}
        self.weights.reset()
        raise ValueError("Research session ended without submit_candidate")

    def close(self):
        self.workspace.close()
