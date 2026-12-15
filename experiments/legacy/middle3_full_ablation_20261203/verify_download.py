"""Revalidate downloaded records without loading a model or a remote filesystem."""
import hashlib
import json
from pathlib import Path
import runner

HERE=Path(__file__).resolve().parent
protocol=runner.read_json(HERE/'protocol.json')
runner.check_seal(protocol,'protocol_sha256')
assert protocol['protocol_sha256']=='7773a9d4c52ba4e588f8aa927852702d2b1a7d0870f6aeed357695865d1d2e7d'
rows={}
completions={}
for c in runner.CONDITIONS:
    completion,runtime=runner.validate_condition(HERE/'full'/c,protocol,'full',c)
    assert completion['cases']==183
    completions[c]=completion['complete_sha256']
    rows[c]=[runner.read_json(HERE/'full'/c/'records'/runner.record_name(case)) for case in protocol['cases']]
summary=runner.read_json(HERE/'results.json')
assert summary['protocol_sha256']==protocol['protocol_sha256']
computed={}
for split in ('train','test'):
    computed[split]={}
    for c,records in rows.items():
        selected=[r for r in records if r['split']==split]
        m={'cases':len(selected),'instructions':sum(len(r['input']['instruction_id_list']) for r in selected)}
        for mode in ('strict','loose'):
            m[mode+'_prompts']=sum(r['score'][mode+'_prompt'] for r in selected)
            m[mode+'_instructions']=sum(sum(r['score'][mode+'_instructions']) for r in selected)
        assert summary['splits'][split]['metrics'][c]==m
        computed[split][c]=m
assert computed['train']['base']['strict_prompts']==15
assert computed['train']['both']['strict_prompts']==17
assert computed['test']['base']['strict_prompts']==83
assert computed['test']['both']['strict_prompts']==90
historical=sum(all(r['historical_reproduction'].values()) for c in ('base','both') for r in rows[c])
assert historical==366
out={'protocol_sha256':protocol['protocol_sha256'],'complete_hashes':completions,
     'verified_records':sum(map(len,rows.values())),'historical_reproduced_records':historical,'metrics':computed,
     'source':'downloaded per-case records independently checked with runner validation and recomputed metric counts'}
(HERE/'independent_result_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=True))
