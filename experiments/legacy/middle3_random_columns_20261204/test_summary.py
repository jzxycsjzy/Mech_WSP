import copy
import unittest
import summarize as s


def row(cid, strict, loose, text='abc', split='test', ids=None):
    return dict(case_id=str(cid),split=split,input=dict(instruction_id_list=ids or ['x'],kwargs=[{} for _ in strict],prompt='p'),
        generation=dict(response=text,token_ids=[1,2,3,4],finish_reason='eos',generated_tokens=4),
        score=dict(strict_prompt=all(strict),loose_prompt=all(loose),strict_instructions=strict,loose_instructions=loose),
        quality_indicators=dict(flags=[]),record_sha256='abc')


class SummaryTests(unittest.TestCase):
    def test_strict_loose_and_rules_with_repeated_ids(self):
        b=[row('1',[False,True],[True,True],ids=['x','x'])]
        a=[row('1',[True,False],[True,True],text='def',ids=['x','x'])]
        t=s.transitions(b,a)
        self.assertEqual(t['net'],0)
        self.assertEqual(t['instruction_gains'],[dict(case_id='1',index=0,instruction_id='x')])
        self.assertEqual(t['instruction_losses'],[dict(case_id='1',index=1,instruction_id='x')])
        self.assertEqual(t['changed_responses'],['1'])
        self.assertEqual(s.transitions(b,a,'loose')['instruction_losses'],[])

    def test_fixed_random_distribution_and_pairing(self):
        base=[row('1000497',[False],[False],split='train'),row('1',[False],[False]),row('2',[True],[True])]
        records={c:copy.deepcopy(base) for c in s.CONDITIONS}
        records['edited'][1]['score']=dict(strict_prompt=True,loose_prompt=True,strict_instructions=[True],loose_instructions=[True])
        records['columns_random_00'][1]['score']=copy.deepcopy(records['edited'][1]['score'])
        records['columns_random_01'][2]['score']=dict(strict_prompt=False,loose_prompt=False,strict_instructions=[False],loose_instructions=[False])
        records['columns_random_00'][1]['generation']['finish_reason']='length'
        controls={c:dict(norms={},combined_frobenius=0,seed=None,tensor_sha256=None,parameter_hashes={}) for c in s.CONDITIONS}
        result,paired=s.analyze(records,controls)
        d=result['random_distribution']
        self.assertEqual(d['strict_net']['values'],[1,-1,0])
        self.assertEqual(d['strict_net']['mean'],0)
        self.assertEqual(d['strict_net']['n'],3)
        self.assertEqual(d['add_one_descriptive_tail_rank'],2/4)
        self.assertIn('not a confirmatory p value',d['tail_rank_note'])
        self.assertEqual(result['splits']['test']['edit_overlap']['columns_random_00']['shared_real_gains'],['1'])
        self.assertEqual(len(paired),3)
        self.assertEqual(result['historical_sensitivity']['historical_base_and_edited_both_eos']['case_ids'],['1','2'])
        self.assertEqual(result['splits']['test']['diagnostics']['columns_random_00']['newly_non_eos_strict_flips'],{'gained':['1'],'lost':[]})
        records['columns_random_02'].reverse()
        with self.assertRaisesRegex(ValueError,'order'):s.analyze(records,controls)

    def test_summary_retains_mapping_overlap_norm_and_weight_identity(self):
        base=[row('1000497',[False],[False],split='train'),row('1',[False],[False],ids=['punctuation:no_comma'])]
        records={c:copy.deepcopy(base) for c in s.CONDITIONS}
        norms={f'model.layers.{layer}.mlp.down_proj.weight':dict(effective_frobenius=1.5,expected_frobenius=1.5,
            relative_error=0,source_columns=[1,3],destination_columns=[3,5],support_columns=[3,5],
            overlap_columns=[3],overlap_count=1,fixed_points=0,scale=1.00001,rounding_residual_frobenius=1e-8)
            for layer in (12,13)}
        controls={c:dict(norms=norms if c.startswith('columns_') else {},combined_frobenius=2.121,
            seed=2026120410+i if c.startswith('columns_') else None,tensor_sha256='weight-'+c,
            parameter_hashes={'model.layers.12.mlp.down_proj.weight':'tensor-'+c}) for i,c in enumerate(s.CONDITIONS)}
        result,_=s.analyze(records,controls)
        mapping=result['column_mapping']['columns_random_00']['model.layers.12.mlp.down_proj.weight']
        self.assertEqual(mapping['source_columns'],[1,3])
        self.assertEqual(mapping['destination_columns'],[3,5])
        self.assertEqual(mapping['overlap_columns'],[3])
        self.assertEqual(mapping['overlap_count'],1)
        self.assertEqual(mapping.get('fixed_points'),0)
        self.assertEqual(result['norms']['columns_random_00']['per_tensor'],norms)
        self.assertEqual(result['norms']['columns_random_00']['tensor_sha256'],'weight-columns_random_00')
        result['historical_reproduction']=dict(matched_records=366,expected_records=366)
        text=s.report(result)
        self.assertIn('随机列',text)
        self.assertIn('源列',text)
        self.assertIn('交集',text)
        self.assertNotIn('高斯',text)
        self.assertNotIn('五个',text)

    def test_diagnostic_threshold(self):
        r=row('1',[False],[False]); r['generation']['token_ids']=[7]*13
        d=s.diagnostic(r)
        self.assertEqual(d['max_repeated_token_4gram'],10)
        self.assertEqual(d['distinct_token_4gram_fraction'],.1)


if __name__=='__main__':unittest.main()
