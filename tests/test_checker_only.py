import copy
from dataclasses import replace

from test_research import research_tools
from lrp_editing.quality import preservation_issues, quality_flags


def test_official_only_allows_checker_pass_despite_repetition_and_length(dataset, tmp_path):
    tools = research_tools(dataset, tmp_path)
    try:
        old = copy.deepcopy(tools.baseline['smoke-1'])
        new = copy.deepcopy(old)
        new['score']['strict_prompt'] = True
        new['score']['strict_instructions'] = [True]
        new['generation']['response'] = 'Repeat this sentence forever. ' * 100
        new['generation']['finish_reason'] = 'length'
        assert 'severe_repetition' in quality_flags(new)
        assert preservation_issues([old], [new], official_only=True) == []
        assert preservation_issues([old], [new])
        lost = copy.deepcopy(new)
        lost['score']['strict_instructions'] = [False]
        assert preservation_issues([new], [lost], official_only=True)
    finally:
        tools.close()


def test_astra_reset_and_abandon_cannot_discard_best_official_candidate(dataset, tmp_path):
    tools = research_tools(dataset, tmp_path)
    tools.limits = replace(tools.limits, official_checker_only=True)
    try:
        tools.weights.edit_weight('weight', 'set', 1, 'checker improvement')
        measured = tools.evaluate_cases(['smoke-1', 'passing'], 'edited')
        assert measured['candidate_verification']['eligible']
        tools.weights.reset()
        tools.submit_candidate('I dislike the content and want the parent', [])
        result = tools.finalize('completed')
        assert result['choice'] == 'official_best'
        assert tools.weights.parameters['weight'].item() == 1
    finally:
        tools.close()


def test_checker_only_does_not_promote_unmeasured_weights(dataset, tmp_path):
    tools = research_tools(dataset, tmp_path)
    tools.limits = replace(tools.limits, official_checker_only=True)
    try:
        tools.weights.edit_weight('weight', 'set', 1, 'unmeasured trial')
        result = tools.finalize('completed')
        assert result['choice'] == 'parent_fallback'
        assert tools.weights.parameters['weight'].item() == 0
    finally:
        tools.close()
