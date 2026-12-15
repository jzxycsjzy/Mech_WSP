import unittest
import comparison

def rows(passes):
    return [dict(case_id=str(i), input={'instruction_id_list':['rule']},
                 generation={'token_ids':[i,int(p)],'response':str(p),'finish_reason':'stop'},
                 score={'strict_prompt':p,'loose_prompt':p,'strict_instructions':[p],'loose_instructions':[p]})
            for i,p in enumerate(passes)]

class ComparisonTests(unittest.TestCase):
    def test_paired_gain_loss_and_repaired_old_damage_are_separate(self):
        value=comparison.endpoint_contrasts(rows([False,True,False,True]),
            rows([True,False,False,True]),rows([False,True,True,True]))
        self.assertEqual(value['epoch1_to_epoch2']['fixed'],['1','2'])
        self.assertEqual(value['epoch1_to_epoch2']['regressed'],['0'])
        self.assertEqual(value['epoch1_to_epoch2']['delta_percentage_points'],25)
        self.assertEqual(value['trajectory']['lost_epoch1_gains'],['0'])
        self.assertEqual(value['trajectory']['repaired_epoch1_damage'],['1'])
        self.assertEqual(value['original_to_epoch2']['fixed'],['2'])
    def test_missing_and_duplicate_cases_fail_closed(self):
        for bad in [rows([True]),rows([True,False])+rows([True])]:
            with self.assertRaises(ValueError):
                comparison.endpoint_contrasts(rows([True,False]),rows([True,False]),bad)
    def test_same_score_different_case_order_cannot_be_paired(self):
        with self.assertRaises(ValueError):
            comparison.endpoint_contrasts(rows([True,False]),rows([True,False])[::-1],rows([True,False]))
    def test_missing_score_cannot_be_treated_as_a_failure(self):
        bad=rows([False]);del bad[0]['score']
        with self.assertRaises(ValueError):
            comparison.endpoint_contrasts(rows([False]),rows([False]),bad)
    def test_same_id_with_changed_question_cannot_be_compared(self):
        old,new=rows([True]),rows([True])
        new[0]['input']['prompt']='different question'
        with self.assertRaises(ValueError):comparison.pair(old,new)
    def test_invalid_rule_result_cannot_create_valid_prompt_score(self):
        for value in ([],[1],[False]):
            bad=rows([True]);bad[0]['score']['strict_instructions']=value
            with self.assertRaises(ValueError):comparison.pair(rows([True]),bad)

if __name__=='__main__':unittest.main()
