"""CPU controls for the opt-in multi-document reader."""
from pathlib import Path
import json

import numpy as np
import pytest

from origami.inquiry.policy import recipes
from origami.inquiry.runtime import retrieve
from origami.inquiry.search import features, PAIRS
from origami.inquiry.verify import effects


def example():
    path = Path(__file__).parents[1] / 'benchmarks/g40/example.json'
    return json.loads(path.read_text())


def test_recover_unmentioned_title():
    case = example()
    settings = {'base': [1, 1.5, 1, 0, 1, 0, 0, 0, 2.5, 0, 0]}
    for _ in range(10):
        ids = retrieve(case, settings)
        assert {case['docs'][i]['title'] for i in ids} == {'Mira Vale', 'Lantern Season'}
        case['docs'].append(case['docs'].pop(0))


def test_balanced_shift_changes_only_location():
    case = example()
    case['docs'][2]['sentences'] = ['Mira Vale directed Lantern Season.', 'Other films.']
    before = features(case)[0]
    case['docs'][2]['sentences'] = ['Mira Vale directed.', 'Other films Lantern Season.']
    after = features(case)[0]
    ix = PAIRS.tolist().index([2,7])
    np.testing.assert_allclose(before[ix,:7],after[ix,:7])
    assert before[ix,8] == after[ix,8]
    assert before[ix,10] > after[ix,10]


def test_effect_has_no_additive_response_and_is_symmetric():
    assert effects([[-2],[-2],[-3],[-4],[-5]])['joint'] == 0
    for a,b in [(-3,-4),(-4,-3)]:
        assert effects([[-1],[-1],[a],[b],[-5]])['joint'] == 1


def test_recipe_assignment_control():
    f = np.zeros((3,13))
    f[2,8] = 1
    f[1,0] = .1
    w = np.zeros(13)
    w[[0,8]] = 1
    k = recipes(f,{'mixed':w})
    assert k['mixed']==2 and k['sham']==0 and k['ablate']==1


def test_invalid_inputs():
    with pytest.raises(ValueError):
        retrieve({'docs':[],'question':'Where?'},{'base':[]})
    with pytest.raises(ValueError):
        retrieve({'docs':[{'title':'A','sentences':[]}],'question':'Q'},{'base':[]})
