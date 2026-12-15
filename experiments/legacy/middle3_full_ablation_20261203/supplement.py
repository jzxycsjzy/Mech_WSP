"""Post-hoc descriptive tables; does not alter frozen experimental scripts."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
CS=('base','L12_only','L13_only','both')


def analyze(rows):
    sections={}
    for split in ('train','test'):
        selected=[r for r in rows if r['split']==split]
        effects={}
        for name,off,on in [('L12_when_L13_absent','base','L12_only'),
                            ('L12_when_L13_present','L13_only','both'),
                            ('L13_when_L12_absent','base','L13_only'),
                            ('L13_when_L12_present','L12_only','both')]:
            gains=[r['case_id'] for r in selected if not r['conditions'][off]['score']['strict_prompt'] and r['conditions'][on]['score']['strict_prompt']]
            losses=[r['case_id'] for r in selected if r['conditions'][off]['score']['strict_prompt'] and not r['conditions'][on]['score']['strict_prompt']]
            effects[name]={'off':off,'on':on,'n':len(selected),'gains':gains,'losses':losses,
                           'net':len(gains)-len(losses),'delta_percentage_points':100*(len(gains)-len(losses))/len(selected)}
        comma=[]
        for r in selected:
            indices=[i for i,rid in enumerate(r['input']['instruction_id_list']) if rid=='punctuation:no_comma']
            if not indices:continue
            comma.append({'case_id':r['case_id'],'instruction_indices':indices,
                'rule_pass':{c:all(r['conditions'][c]['score']['strict_instructions'][i] for i in indices) for c in CS},
                'prompt_pass':{c:r['conditions'][c]['score']['strict_prompt'] for c in CS},
                'comma_count':{c:r['conditions'][c]['generation']['response'].count(',') for c in CS}})
        patterns={label:[r['case_id'] for r in selected if r['strict_pattern']==label] for label in sorted({r['strict_pattern'] for r in selected})}
        sections[split]={'conditional_effects':effects,'no_comma_cases':comma,'patterns':patterns,
                        'no_comma_totals':{c:{'rule':sum(r['rule_pass'][c] for r in comma),'whole_prompt':sum(r['prompt_pass'][c] for r in comma)} for c in CS}}
    return sections


def render(info,rows):
    lines=['# 单层与组合效果补充','',
      '以下差分在固定的完整回答与 IFEval strict 整题评分上计算。它们描述当前 checkpoint 的消融结果，不用于重新选模型。','',
      '| 数据 | 添加哪一层 | 另一层状态 | 新增通过 | 新增退化 | 净变化 |','|---|---|---|---:|---:|---:|']
    for split in ('train','test'):
        for key,e in info[split]['conditional_effects'].items():
            layer,other=key.split('_when_')
            lines.append(f"| {split} | {layer} | {other} | {len(e['gains'])} | {len(e['losses'])} | {e['net']:+d} |")
    lines+=['','## 20 条禁止逗号测试题','',
            '每格按“该条禁止逗号规则 / 整题所有约束”标注：✓ 表示通过，× 表示失败。','',
            '| Case | Base | L12-only | L13-only | Both |','|---|---|---|---|---|']
    for r in info['test']['no_comma_cases']:
        v=['/'.join('✓' if p else '×' for p in (r['rule_pass'][c],r['prompt_pass'][c])) for c in CS]
        lines.append('| '+r['case_id']+' | '+' | '.join(v)+' |')
    v=[f"{info['test']['no_comma_totals'][c]['rule']}/20；整题 {info['test']['no_comma_totals'][c]['whole_prompt']}/20" for c in CS]
    lines.append('| 合计 | '+' | '.join(v)+' |')
    lines+=['','## 训练目标和同批保护样本','']
    for cid in ('1000497','1001622','1003222'):
        r=next(r for r in rows if r['split']=='train' and r['case_id']==cid)
        lines+=['### '+cid,'',r['input']['prompt'],'']
        for c in CS:
            d=r['conditions'][c]
            lines+=['**'+c+' — '+('通过' if d['score']['strict_prompt'] else '失败')+'**','',d['generation']['response'],'']
    lines+=['## 判读边界','',
            '单层独立通过说明该层修改在这个生成条件下足以得到通过回答；不能据此声称另一层在所有上下文中没有作用。两层组合后的正负差分可能来自生成路径改变与二元评分阈值，应结合每题完整回答判断。',
            '', 'L13 是在 L12 已存在时构造的；移除 L12 后出现的表现与“重新从原模型训练一个 L13 编辑”是不同的实验。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    path=HERE/'paired_records.json'
    rows=json.loads(path.read_text(encoding='utf-8'))
    assert len(rows)==183 and len({(r['split'],r['case_id']) for r in rows})==183
    info=analyze(rows)
    assert len(info['test']['no_comma_cases'])==20
    result={'paired_records_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'analysis':info}
    (HERE/'supplement.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (HERE/'supplement.md').write_text(render(info,rows),encoding='utf-8')
    print(json.dumps({s:info[s]['conditional_effects'] for s in info},ensure_ascii=True))
