import importlib.util
import pathlib
import unittest
import sys
from dataclasses import dataclass
from types import MappingProxyType
sys.path.insert(0,str(pathlib.Path(__file__).parent/'code/external/AutoSaddler/src'))

path=pathlib.Path(__file__).parent/'code/src/lrp_editing/evolution/copilot_localizer.py'
spec=importlib.util.spec_from_file_location('localizer_test_subject',path)
subject=importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)

class LocalizerTests(unittest.TestCase):
    def test_usage_preserves_immutable_metadata(self):
        @dataclass
        class Usage:
            input_tokens:int
            provider_metadata:object
        value=subject.serialize_usage(Usage(12,MappingProxyType({'endpoint':'responses'})))
        self.assertEqual(value,{'input_tokens':12,'provider_metadata':{'endpoint':'responses'}})

    def test_single_selector_is_never_panel_consensus(self):
        value=subject.parse_vote_response('error_vote','{"token_index":2,"explanation":"first comma"}',{},'token_index',lambda i:0<=i<4)
        self.assertEqual(value['valid_votes'],1)
        self.assertFalse(value['consensus'])
        self.assertEqual(value['winner'],2)
        self.assertEqual(value['selection_rule'],'single_astra_localizer')

    def test_contrast_abstention_preserved(self):
        value=subject.parse_vote_response('contrast_vote','{"candidate_rank":-1,"explanation":"no local repair"}',{'candidates':[],'eos_offer':'not_offered'},'candidate_rank',lambda i:i==-1)
        self.assertIsNone(value['effective_decision']['token_id'])
        self.assertEqual(value['effective_decision']['outcome'],'abstained')

    def test_contrast_uses_offered_exact_id(self):
        value=subject.parse_vote_response('contrast_vote','{"candidate_rank":0,"explanation":"valid continuation"}',{'candidates':[{'token_id':73}],'eos_offer':'not_offered'},'candidate_rank',lambda i:i==0)
        self.assertEqual(value['effective_decision']['token_id'],73)

    def test_invalid_vote_fails_closed(self):
        for value in ('{"token_index":true,"explanation":"x"}','{"token_index":4,"explanation":"x"}','{"token_index":0}','plain words'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                subject.parse_vote_response('error_vote',value,{},'token_index',lambda i:0<=i<4)

if __name__=='__main__':unittest.main()
