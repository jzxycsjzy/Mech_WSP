"""Adopt only the audited replay seed; native engine measures initial protection."""
from pathlib import Path
import json
import shutil
import detached as d
from configure import SEED, INITIAL, validate_prefix

HERE=Path(__file__).resolve().parent
ORIGINAL='sha256:c851f09a380449b286fdd9c13e5490dd8920095c489fbace218db6400fcdba2e'
BASE='52797835a120bfe265140fc55047b573d2e331e77d7138088eb00786c8ba4787'
BLOB='cd119d3b7457c8b63f9717a0fead0fddf0adf6dfd103ebdffb127921d786adf5'

def audit_source():
    receipt=d.load(HERE/'provenance/source_preservation.json')
    if not receipt.get('complete') or receipt.get('seed_id')!=SEED:
        raise ValueError('Missing independent replay seed receipt')
    d.verify_files(HERE,{p:v['sha256'] for p,v in receipt['files'].items()})
    audit=d.load(HERE/'provenance/source_audit.json')
    proof=validate_prefix(audit)
    if d.sha(HERE/'provenance/seed_source/events.jsonl')!=audit['hashes']['results/epoch1/events.jsonl']:
        raise ValueError('Source prefix journal differs')
    raw=d.load(HERE/'provenance/seed_source'/audit['seed']['record']['artifact']['uri'])
    nonbase={k:v for k,v in raw.items() if v!='base'}
    if nonbase!={'__base_fingerprint__':BASE,'model.layers.14.mlp.down_proj.weight':'sha256:'+BLOB}:
        raise ValueError('Unexpected replay seed tensors')
    return audit,proof,receipt

def bootstrap_seed(host):
    from autosaddler.v2.core.serde import candidate_from,record
    audit,proof,preservation=audit_source()
    if host.weights.base_fingerprint!=BASE:
        raise ValueError('Original model fingerprint differs')
    original=host.space.seed()
    if original.candidate_id!=ORIGINAL:
        raise ValueError('Host must start from the original Qwen3-1.7B tensors')
    if d.load(host.store.run_dir/'base_parameter_hashes.json')!=d.load(HERE/'provenance/seed_source/base_parameter_hashes.json'):
        raise ValueError('Base parameter hashes differ from source run')
    relative=[audit['seed']['record']['artifact']['uri'],f'candidates/{SEED[7:]}/lineage.json',f'tensor_blobs/{BLOB}.safetensors']
    for rel in relative:
        src=HERE/'provenance/seed_source'/rel; dst=d.contained(host.store.run_dir/rel,host.store.run_dir)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copyfile(src,dst)
        if d.sha(dst)!=d.sha(src):raise ValueError('Existing imported seed artifact differs')
    seed=host.space.adopt_initial_candidate(candidate_from(audit['seed']['record']))
    host.seed_id=seed.candidate_id
    receipt={**proof,'schema':'history-only-seed-import/v1','source_journal_sha256':d.sha(HERE/'provenance/seed_source/events.jsonl'),
        'independent_preservation_sha256':d.sha(HERE/'provenance/source_preservation.json'),
        'new_evaluator':host.fingerprint,'original_ancestry':record(original),
        'initial_protection_evidence':'fresh official check by native engine before first iteration',
        'historical_results_are_provenance_only':True}
    path=host.store.run_dir/'seed_reuse.json'
    if path.exists() and d.load(path)!=receipt:raise ValueError('Seed import receipt changed')
    if not path.exists():d.atomic(path,receipt,root=host.store.run_dir)
    return receipt
