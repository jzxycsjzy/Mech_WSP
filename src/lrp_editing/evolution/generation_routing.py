"""Independent search baselines; the engine's official vLLM evidence stays intact."""

from contextlib import contextmanager

from ..evaluation import record


@contextmanager
def editing_baseline(host, official_rows, counted_backend):
    if not getattr(host.config.model, "shared_lrp", False):
        yield {
            "records": official_rows,
            "official_records": official_rows,
            "transformers_records": None,
            "route": "configured",
            "fallback_reason": None,
        }
        return
    cases = host.dataset.select([row["case_id"] for row in official_rows])
    with host.backend.transformers_session():
        host.dataset.assert_unchanged()
        generations = counted_backend.generate(cases)
        if len(generations) != len(cases):
            raise ValueError("TF parent baseline returned the wrong number of generations")
        rows = [
            record(case, generation, host.evaluator.score(case, generation.response))
            for case, generation in zip(cases, generations, strict=True)
        ]
        host.dataset.assert_unchanged()
        if not all(row["score"]["strict_prompt"] for row in rows):
            yield {
                "records": rows,
                "official_records": official_rows,
                "transformers_records": rows,
                "route": "transformers",
                "fallback_reason": None,
            }
            return
    # A perfect TF surrogate must not hide an unresolved official vLLM failure.
    yield {
        "records": official_rows,
        "official_records": official_rows,
        "transformers_records": rows,
        "route": "vllm",
        "fallback_reason": "TF parent passes all cases while official vLLM batch has failures",
    }
