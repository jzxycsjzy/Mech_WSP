"""Four-way, paired IFEval summary. Reads only validated completed records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys

CONDITIONS = ('base', 'L12_only', 'L13_only', 'both')
NO_COMMA = 'punctuation:no_comma'


def metrics(records):
    result = {'cases': len(records), 'instructions': sum(len(r['input']['instruction_id_list']) for r in records)}
    for mode in ('strict','loose'):
        result[mode+'_prompts'] = sum(r['score'][mode+'_prompt'] for r in records)
        result[mode+'_instructions'] = sum(sum(r['score'][mode+'_instructions']) for r in records)
    return result


def transitions(left, right):
    assert len(left) == len(right)
    gained, lost, text_changed = [], [], []
    instruction_gains, instruction_losses = [], []
    for b,a in zip(left,right,strict=True):
        assert b['case_id'] == a['case_id'] and b['input'] == a['input']
        cid = b['case_id']
        if not b['score']['strict_prompt'] and a['score']['strict_prompt']:
            gained.append(cid)
        if b['score']['strict_prompt'] and not a['score']['strict_prompt']:
            lost.append(cid)
        if b['generation']['response'] != a['generation']['response']:
            text_changed.append(cid)
        for i,(bid,kw,bp,ap) in enumerate(zip(b['input']['instruction_id_list'],b['input']['kwargs'],
                b['score']['strict_instructions'],a['score']['strict_instructions'],strict=True)):
            target = instruction_gains if not bp and ap else instruction_losses if bp and not ap else None
            if target is not None:
                target.append({'case_id':cid,'index':i,'instruction_id':bid,'kwargs':kw})
    return {'gained':gained,'lost':lost,'changed_responses':text_changed,
            'instruction_gains':instruction_gains,'instruction_losses':instruction_losses}


def response_diagnostics(r):
    ids = r['generation']['token_ids']
    grams = Counter(tuple(ids[i:i+4]) for i in range(max(0,len(ids)-3)))
    return {'tokens':len(ids), 'finish_reason':r['generation']['finish_reason'],
            'max_repeated_token_4gram':max(grams.values(),default=0),
            'distinct_token_4gram_fraction':len(grams)/sum(grams.values()) if grams else None,
            'comma_count':r['generation']['response'].count(',')}


def analyze(records):
    by = {split:{c:[r for r in records[c] if r['split']==split] for c in CONDITIONS} for split in ('train','test')}
    result = {'conditions':list(CONDITIONS),'splits':{},'diagnostic_note':
        'Token 4-gram repetition and max-length endings are diagnostics, not semantic quality scores.',
        'interpretation_note':'Fixed retrospective evaluation on a reused historical set; no new model selection. L13 was originally derived with L12 present, so L13_only is a removal intervention, not an independently trained edit.'}
    paired = []
    for split,group in by.items():
        ids=[r['case_id'] for r in group['base']]
        lookup={c:{r['case_id']:r for r in group[c]} for c in CONDITIONS}
        for c in CONDITIONS:
            assert [r['case_id'] for r in group[c]]==ids
        met={c:metrics(group[c]) for c in CONDITIONS}
        transition={c:transitions(group['base'],group[c]) for c in CONDITIONS if c!='base'}
        patterns=defaultdict(list)
        per_rule={}
        diagnostics={}
        for c in CONDITIONS:
            ds=[response_diagnostics(r) for r in group[c]]
            diagnostics[c]={'total_tokens':sum(d['tokens'] for d in ds),
                'median_tokens':statistics.median(d['tokens'] for d in ds),
                'length_ended':[r['case_id'] for r in group[c] if r['generation']['finish_reason']=='length'],
                'repeated_token_4gram_at_least_10':[r['case_id'] for r,d in zip(group[c],ds) if d['max_repeated_token_4gram']>=10]}
        for cid in ids:
            rows={c:lookup[c][cid] for c in CONDITIONS}
            b=rows['base']
            pattern=''.join('1' if rows[c]['score']['strict_prompt'] else '0' for c in CONDITIONS)
            patterns[pattern].append(cid)
            for i,rid in enumerate(b['input']['instruction_id_list']):
                rule=per_rule.setdefault(rid,{'n':0,**{c:{'strict':0,'loose':0,'fixed':[],'regressed':[]} for c in CONDITIONS}})
                rule['n']+=1
                for c in CONDITIONS:
                    for mode in ('strict','loose'):
                        rule[c][mode]+=int(rows[c]['score'][mode+'_instructions'][i])
                    before=b['score']['strict_instructions'][i]
                    after=rows[c]['score']['strict_instructions'][i]
                    if not before and after:rule[c]['fixed'].append({'case_id':cid,'index':i})
                    if before and not after:rule[c]['regressed'].append({'case_id':cid,'index':i})
            paired.append({'split':split,'case_id':cid,'input':b['input'],'strict_pattern':pattern,
                'strict_prompt_interaction':int(rows['both']['score']['strict_prompt'])-int(rows['L12_only']['score']['strict_prompt'])-int(rows['L13_only']['score']['strict_prompt'])+int(b['score']['strict_prompt']),
                'conditions':{c:{'generation':rows[c]['generation'],'score':rows[c]['score'],
                    'diagnostics':response_diagnostics(rows[c]),'record_sha256':rows[c]['record_sha256']} for c in CONDITIONS}})
        historic=transition['both']
        focus={}
        for direction,key in [('gain','gained'),('loss','lost')]:
            focus[direction]=[]
            for cid in historic[key]:
                focus[direction].append({'case_id':cid,'strict_pass':{c:lookup[c][cid]['score']['strict_prompt'] for c in CONDITIONS},
                    'changed_checks':{c:{'fixed':[x for x in transition[c]['instruction_gains'] if x['case_id']==cid],
                        'regressed':[x for x in transition[c]['instruction_losses'] if x['case_id']==cid]} for c in CONDITIONS if c!='base'}})
        result['splits'][split]={'metrics':met,'versus_base':transition,'patterns':dict(sorted(patterns.items())),
            'per_rule':per_rule,'diagnostics':diagnostics,'historical_flips':focus,
            'strict_prompt_interaction_sum':met['both']['strict_prompts']-met['L12_only']['strict_prompts']-met['L13_only']['strict_prompts']+met['base']['strict_prompts']}
    return result,paired


def report(result):
    out=['# Middle3 完整生成消融','',
        '四组只改变已选 checkpoint 的两个 tensor 是否装载；L12/L13 使用模型的零起始编号。未重新训练或用测试结果选模。','',
        'L13 修改最初是在已有 L12 修改的模型上构造的；L13-only 用于检验移除 L12 后的行为，不能视为独立训练的 L13 编辑。','',
        '## 四组结果','', '| 数据 / 条件 | Strict 整题 | Loose 整题 | Strict 规则 | 相对原模型新增通过 / 退化 |','|---|---:|---:|---:|---:|']
    for split in ('train','test'):
        section=result['splits'][split]
        for c in CONDITIONS:
            m=section['metrics'][c]
            tr=section['versus_base'].get(c,{'gained':[],'lost':[]})
            out.append(f"| {split} / {c} | {m['strict_prompts']}/{m['cases']} | {m['loose_prompts']}/{m['cases']} | {m['strict_instructions']}/{m['instructions']} | +{len(tr['gained'])} / −{len(tr['lost'])} |")
    test=result['splits']['test']
    out+=['','## 原有 15 条收益和 8 条损伤','', '| Case | 原有变化 | Base | L12-only | L13-only | Both |','|---|---|---:|---:|---:|---:|']
    for direction in ('gain','loss'):
        for row in test['historical_flips'][direction]:
            marks=' | '.join('通过' if row['strict_pass'][c] else '失败' for c in CONDITIONS)
            out.append(f"| {row['case_id']} | {'新增通过' if direction=='gain' else '新增退化'} | {marks} |")
    out+=['','## 全测试集的组合模式','',
        '顺序为 Base / L12-only / L13-only / Both，1 为 strict 整题通过。该表覆盖全部 162 题，也包含单层条件产生的新变化。','',
        '| 模式 | 数量 | Case IDs |','|---|---:|---|']
    for pattern,ids in test['patterns'].items():out.append(f"| {pattern} | {len(ids)} | {', '.join(ids)} |")
    out+=['','## 禁止逗号与生成诊断','']
    rule=test['per_rule'].get(NO_COMMA)
    if rule:
        out.append('禁止逗号规则通过数：'+ '；'.join(f"{c} {rule[c]['strict']}/{rule['n']}" for c in CONDITIONS)+'。这里统计规则本身，非所有组合约束同时通过。')
    out+=['','| 条件 | 总生成 token | 2048 上限截断题数 | 4-token 片段重复 ≥10 次的题数 |','|---|---:|---:|---:|']
    for c in CONDITIONS:
        d=test['diagnostics'][c]
        out.append(f"| {c} | {d['total_tokens']} | {len(d['length_ended'])} | {len(d['repeated_token_4gram_at_least_10'])} |")
    out+=['','这些是长度和重复诊断，不能替代对内容正确性、任务完成度的判断。',
          '',f"Strict 整题通过数的组合差分（Both − L12 − L13 + Base）为 {test['strict_prompt_interaction_sum']}。这是这一批题上的二元评分差分，不能单独证明普遍协同或泛化。",
          '','## 证据与边界','',
          f"Base / Both 历史复现：{result['historical_reproduction']['matched_records']}/{result['historical_reproduction']['expected_records']} 条逐题 token、文本、结束原因及分数一致。",
          '','- `results.json`：全部指标、逐规则转移、案例列表、诊断。',
          '- `paired_records.json`：183 条题目在四个条件下的完整回答和 token。',
          '- `full/<condition>/records/`：带输入、模型审计和内容 hash 的逐题原始记录。',
          '- `protocol.json`：固定数据、历史参照、生成设置及源文件 hashes。',
          '','162 题是已反复查看的历史比较集；该消融用于解释当前编辑的行为，不能作为新的盲测泛化结论。']
    return '\n'.join(out)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    # Run the runner's complete coverage, integrity, audit and historical checks.
    subprocess.run([sys.executable,'-B',str(out/'runner.py'),'validate','--out',str(out),'--stage','full'],check=True)
    protocol=json.loads((out/'protocol.json').read_text())
    expected=[(v['split'],v['case_id']) for v in protocol['cases']]
    records={c:[json.loads((out/'full'/c/'records'/f'{split}__{cid}.json').read_text()) for split,cid in expected] for c in CONDITIONS}
    result,paired=analyze(records)
    result['protocol_sha256']=protocol['protocol_sha256']
    result['historical_reproduction']={'matched_records':sum(len(records[c]) for c in ('base','both')),
        'expected_records':2*len(expected),'validated_by':'runner validate --stage full'}
    for name,value in [('results.json',result),('paired_records.json',paired)]:
        temporary=out/(name+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        temporary.replace(out/name)
    (out/'report.md').write_text(report(result),encoding='utf-8')
    print(json.dumps({'status':'summarized','metrics':{s:result['splits'][s]['metrics'] for s in ('train','test')}},ensure_ascii=False))


if __name__=='__main__':main()
