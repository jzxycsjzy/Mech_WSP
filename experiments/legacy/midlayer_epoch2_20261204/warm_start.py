"""Warm-start verification and candidate-space adapter for the frozen E1 runtime."""
from pathlib import Path


def _json_arrays(value):
    """Match JSON's tuple/list representation without coercing scalar values."""
    if isinstance(value, (tuple, list)):
        return [_json_arrays(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_arrays(item) for key, item in value.items()}
    return value


def compare_endpoint_records(expected, actual, case_ids):
    # generation_record uses dataclasses.asdict: token_ids remains a tuple until
    # saved to JSON. Fresh inference and persisted E1 records must compare the
    # same values and order, independent of this serialization-only distinction.
    expected, actual = _json_arrays(expected), _json_arrays(actual)
    case_ids = list(case_ids)
    if (len(case_ids) != len(set(case_ids)) or
            [row.get('case_id') for row in expected] != case_ids or
            [row.get('case_id') for row in actual] != case_ids):
        raise RuntimeError('Endpoint reproduction coverage or case order differs')
    for before, after in zip(expected, actual, strict=True):
        case_id = before['case_id']
        for row in (before, after):
            if ('error' in row or not isinstance(row.get('score'), dict) or
                    not isinstance(row.get('generation', {}).get('token_ids'), list)):
                raise RuntimeError(f'Endpoint reproduction lacks valid generation/score: {case_id}')
        for key in ('generation', 'score', 'case_fingerprint', 'model_input'):
            if before.get(key) != after.get(key):
                raise RuntimeError(f'Endpoint reproduction {key} differs for case {case_id}')
    return dict(complete=True, cases=len(case_ids), case_ids=case_ids,
                tokens_equal=True, scores_equal=True)


def install_seed(host, checkpoint, expected_candidate_id):
    """Install the E1 overlay as the only engine seed without rebasing tensor deltas.

    WeightSpace.capture() must retain its all-original `_baseline`: using the E1
    map there would resurrect an E1 edit after a later tensor reset to base.
    Only seed() changes; checkpoint originals and fingerprint remain immutable.
    """
    from autosaddler.v2.core.domain import canonical_json, sha256_digest
    from lrp_editing.evolution.space import WeightSpace

    class EpochSeedSpace(WeightSpace):
        def seed(self):
            return self._publish(self._epoch_seed, parent_ids=(), change=None)

    original_id = getattr(host, 'original_seed_id', host.seed_id)
    fingerprint = host.weights.base_fingerprint
    host.weights.load_checkpoint(Path(checkpoint))
    space = EpochSeedSpace(host.weights, host.backend, host.store.run_dir)
    space._epoch_seed = space.capture()
    candidate_id = sha256_digest(canonical_json(space._epoch_seed))
    if candidate_id != expected_candidate_id:
        raise RuntimeError(f'E1 selected checkpoint candidate mismatch: {candidate_id}')
    if host.weights.base_fingerprint != fingerprint:
        raise RuntimeError('Warm start changed the immutable original base fingerprint')
    seed = space.seed()
    host.space = space
    host.original_seed_id = original_id
    host.seed_id = seed.candidate_id
    host.space.checkout(host.seed_id)
    return dict(seed_candidate_id=host.seed_id, original_candidate_id=original_id,
                base_fingerprint=fingerprint, cumulative_edited_weights=host.weights.changed_names(),
                population='fresh; selected E1 candidate only', inherited_history=False)
