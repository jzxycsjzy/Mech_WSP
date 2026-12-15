"""Iteration-scoped cumulative repair over live weights, without scratch DAG nodes."""

import json
import time
from contextlib import nullcontext

from ..evaluation import record
from ..io import file_hash
from .online import digest
from .settings import write_json4


class RepairContext:
    def __init__(self, host, frozen, weights, backend, routes, deadline, budget=None):
        self.host, self.frozen, self.weights = host, dict(frozen), weights
        self.backend, self.routes, self.deadline, self.budget = backend, routes, deadline, budget
        self.parent_id = frozen["working_parent_candidate_id"]
        targets, protected = frozen["target_case_ids"], frozen["protected_case_ids"]
        train = set(host.manifest["splits"]["train"])
        if (len(targets) != 1 or len(protected) != len(set(protected))
                or not set(targets + protected) <= train):
            raise ValueError("Repair scope must contain one target and unique protected TRAIN cases")
        if frozen.get("schema_version") != "autosaddler-training-protection/v1":
            raise ValueError("Unsupported repair transaction schema")
        self.history_only = frozen.get("history_only_acceptance", False)
        self.max_history_failures = frozen.get("training_protection_max_failures", 0)
        if (type(self.history_only) is not bool
                or type(self.max_history_failures) is not int
                or self.max_history_failures < 0
                or (self.max_history_failures and not self.history_only)):
            raise ValueError("Invalid historical protection failure allowance")
        self.scope = list(dict.fromkeys([*protected, *targets]))
        self.identity = {
            "frozen": frozen, "dataset": host.dataset.fingerprint,
            "protocol": host.fingerprint,
            "cases": {c.case_id: c.fingerprint for c in host.dataset.select(self.scope)},
        }
        self.root = host.store.run_dir / "repair_transactions" / digest(frozen["transaction_id"])
        self.path = self.root / "constraints.json"
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state["identity"] != self.identity:
                raise ValueError("Repair transaction identity changed")
            active = self.state["active_case_ids"]
            if (not active or active[0] != targets[0] or len(active) != len(set(active))
                    or not set(active) <= set(self.scope)):
                raise ValueError("Invalid persisted repair constraints")
        else:
            self.state = {"identity": self.identity, "active_case_ids": list(targets),
                          "active_epoch": 0, "checks": 0, "force_official_search": False}
            self._save()
        # A retry starts at W0 with the existing union and spent budget. Old certification
        # cannot certify a new in-memory attempt, even if a previous guard had succeeded.
        self.certificate = None
        self._official_search = False

    @property
    def active_case_ids(self):
        return list(self.state["active_case_ids"])

    def _save(self):
        write_json4(self.path, self.state, durable=True)

    def accepts_records(self, rows, required_ids):
        """Apply the same target-mandatory rule to active and complete guard evidence."""
        required = set(required_ids)
        ids = [row["case_id"] for row in rows]
        targets = set(self.frozen["target_case_ids"])
        if (len(ids) != len(required) or set(ids) != required
                or not targets <= required or not required <= set(self.scope)
                or any(type(row["score"]["strict_prompt"]) is not bool
                       or row["case_fingerprint"] != self.identity["cases"][row["case_id"]]
                       for row in rows)):
            return False
        failed = {row["case_id"] for row in rows if not row["score"]["strict_prompt"]}
        return not (failed & targets) and len(failed - targets) <= self.max_history_failures

    def candidate_fingerprint(self):
        self.host.space.absorb_session_originals(self.weights)
        return "sha256:" + digest(self.host.space.capture())

    def official_route(self):
        factory = getattr(self.host.backend, "official_session", None)
        return factory() if factory is not None else nullcontext()

    def enable_official_search(self):
        if not self._official_search:
            self.routes.enter_context(self.official_route())
            self._official_search = True
        self.state["force_official_search"] = True
        self._save()

    def _generate(self, ids):
        if self.budget is not None:
            self.budget.charge("forward")
        self.host.dataset.assert_unchanged()
        cases = self.host.dataset.select(ids)
        generations = self.backend.generate(cases)
        if len(generations) != len(cases):
            raise ValueError("Repair generation has incomplete case coverage")
        rows = [record(case, gen, self.host.evaluator.score(case, gen.response))
                for case, gen in zip(cases, generations, strict=True)]
        self.host.dataset.assert_unchanged()
        return rows

    def parent_evidence(self, ids):
        """Measure true W0 baselines/anchors and restore live Wt even on errors."""
        fingerprint = self.candidate_fingerprint()
        try:
            with self.weights.original_weights():
                self.backend.reload_weights(self.weights.revision)
                if self.candidate_fingerprint() != self.parent_id:
                    raise ValueError("Repair baseline is not the frozen working parent")
                rows = self._generate(ids)
                official_rows = rows
                if getattr(self.host.backend, "_transformers_depth", 0) > 0:
                    with self.official_route():
                        official_rows = self._generate(ids)
                # The working DAG parent can differ from the accepted incumbent. Its
                # pre-existing deficits are diagnostic, never grounds to shrink protection.
                deficits = self.state.setdefault("working_parent_deficits", [])
                for row in official_rows:
                    key = row["case_id"]
                    if (key in self.frozen["protected_case_ids"]
                            and not row["score"]["strict_prompt"] and key not in deficits):
                        deficits.append(key)
                self._save()
                write_json4(self.root / f"parent-evidence-{digest(rows)[:16]}.json",
                            {"candidate_id": self.parent_id, "records": rows,
                             "official_records": official_rows,
                             "protocol": self.host.fingerprint})
                started = time.monotonic()
                try:
                    anchors = self.host.attributions(self.parent_id, rows)
                finally:
                    if self.deadline is not None and hasattr(self.deadline, "extend"):
                        self.deadline.extend(time.monotonic() - started)
                return rows, anchors
        finally:
            self.backend.reload_weights(self.weights.revision)
            if self.candidate_fingerprint() != fingerprint:
                raise ValueError("Preparing repair evidence changed live candidate weights")

    def guard_current(self, tools, records):
        """The official complete P+x check is read-only and bound to one weight hash."""
        self.certificate = None
        fingerprint = self.candidate_fingerprint()
        with self.official_route():
            rows = self._generate(self.scope)
        if self.candidate_fingerprint() != fingerprint:
            raise ValueError("Weights changed during the official protection check")
        failed = [row["case_id"] for row in rows if not row["score"]["strict_prompt"]]
        accepted = self.accepts_records(rows, self.scope)
        added = [key for key in failed if key not in self.active_case_ids]
        if added:
            self.state["active_case_ids"].extend(added)
            self.state["active_epoch"] += 1
        self.state["checks"] += 1
        result = {
            "accepted": accepted, "candidate_fingerprint": fingerprint,
            "active_case_ids": self.active_case_ids,
            "active_epoch": self.state["active_epoch"], "failed_case_ids": failed,
            "new_counterexamples": added, "transaction_id": self.frozen["transaction_id"],
            "incumbent_candidate_id": self.frozen["incumbent_candidate_id"],
            "protocol": self.host.fingerprint,
            "transaction_identity": self.identity,
            "observations_sha256": digest(rows),
        }
        # The union is durable BEFORE graph preparation; failures cannot erase counterexamples.
        self._save()
        write_json4(self.root / f"guard-{self.state['checks']:06d}.json",
                    {**result, "identity": self.identity, "records": rows})
        if not accepted:
            # A TF-passing candidate can fail the official decoder. Continue on that decoder
            # for the rest of this transaction; do not loop on unchanged surrogate passes.
            if set(failed) & set(key for key in self.active_case_ids if key not in added):
                self.enable_official_search()
            if added:
                try:
                    parent_rows, anchors = self.parent_evidence(added)
                    tools.ensure_cases(self.host.dataset.select(added), parent_rows, anchors)
                except (ValueError, OSError) as error:
                    # Ordinary invalid tool arguments are recoverable inside a session;
                    # half-exposed constraints are not. Retry from W0 with the durable union.
                    raise RuntimeError("Repair case preparation failed") from error
            result["working_parent_deficit_case_ids"] = list(
                self.state.get("working_parent_deficits", [])
            )
            exposed_rows = [row for row in rows if row["case_id"] in self.active_case_ids]
            attribution = getattr(tools, "edited_attribution", None)
            if attribution is not None:
                details, files = attribution.refresh(exposed_rows)
                for row in exposed_rows:
                    key = row["case_id"]
                    tools.attribution_files.pop(key, None)
                    tools._graph_revisions[key] = self.weights.revision
                tools.attribution_files.update(files)
                result["attribution"] = details
            result["records"] = exposed_rows
            result["search_route"] = "official" if self._official_search else "current"
            write_json4(self.root / f"guard-{self.state['checks']:06d}.json",
                        {**result, "identity": self.identity, "records": rows})
        receipt = self.root / f"guard-{self.state['checks']:06d}.json"
        result["guard_receipt"] = {"filename": receipt.name, "sha256": file_hash(receipt)}
        if accepted:
            self.certificate = dict(result)
        return result

    def validate_certificate(self, certificate):
        """Re-read the receipt; missing, altered or differently scoped evidence is ineligible."""
        try:
            if (certificate.get("accepted") is not True
                    or certificate["transaction_identity"] != self.identity
                    or certificate["candidate_fingerprint"] != self.candidate_fingerprint()
                    or set(certificate["active_case_ids"]) != set(self.active_case_ids)
                    or certificate["active_epoch"] != self.state["active_epoch"]):
                return False
            ref = certificate["guard_receipt"]
            path = (self.root / ref["filename"]).resolve()
            if not path.is_relative_to(self.root.resolve()) or file_hash(path) != ref["sha256"]:
                return False
            saved = json.loads(path.read_text())
            rows = saved["records"]
            self.host.dataset.assert_unchanged()
            return bool(
                saved["accepted"] is True
                and saved["transaction_identity"] == self.identity
                and saved["candidate_fingerprint"] == certificate["candidate_fingerprint"]
                and saved["active_epoch"] == certificate["active_epoch"]
                and set(saved["active_case_ids"]) == set(self.active_case_ids)
                and digest(rows) == certificate["observations_sha256"]
                and [row["case_id"] for row in rows] == self.scope
                and self.accepts_records(rows, self.scope)
            )
        except (ValueError, KeyError, TypeError, OSError):
            return False
