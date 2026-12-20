"""CPU-only invariances for the experimental G41 reader."""
import json
from pathlib import Path

import numpy as np
import pytest

from origami.inquiry.synthesis import condition, represent, result, select
from origami.inquiry.synthesis_runtime import validate


def example():
    return json.loads((Path(__file__).parents[1] / 'benchmarks/g41/example.json').read_text())


def test_shared_title_and_role():
    c = example()
    validate(c)
    for key in [[2, 7], [7, 2]]:
        r = represent(c, key)['residual']
        assert r['pivot'] == 'Lantern Season' and r['observed']
        assert r['target'] == 7 and r['target_sentence'] == 1
        assert 'city' in r['unresolved'] and 'mira' not in r['unresolved']


def test_intervention_and_restoration():
    c = example()
    c['docs'][2]['sentences'] = ['Mira Vale recorded her first feature with Jasper.',
                                 'Mira Vale recorded her last feature with Beacon.']
    c['docs'][7] = dict(title='Venue list', sentences=['Jasper premiered in Lisbon.',
                                                       'Beacon premiered in Denver.'])
    for expected, entry in [('Jasper', 0), ('Beacon', 1), ('Jasper', 0)]:
        r = represent(c, [2, 7])['residual']
        assert (r['pivot'], r['target_sentence']) == (expected, entry)
        c['docs'][2]['sentences'] = [s.replace('Beacon','TEMP').replace('Jasper','Beacon')
                                       .replace('TEMP','Jasper') for s in c['docs'][2]['sentences']]


def test_controls_preserve_evidence():
    class Words:
        def encode(self, s, add_special_tokens=False):
            class Encoding:
                ids = s.split()
            return Encoding()
    c = example()
    reps = represent(c, [2, 7])
    prompts = [condition(Words(), c, [2, 7], reps, m+'_resolve')
               for m in ('residual', 'wrong', 'blank')]
    before = [p[:p.index('Follow:')] for p in prompts]
    assert before[0] == before[1] == before[2]
    assert prompts[0] != prompts[1] and prompts[0] != prompts[2]


def test_fallback_and_dependent_labels():
    c = example()
    r = represent(c, [0, 3])['residual']
    assert not r['observed']
    c.update(gold='This answer must never enter', support=[0, 1])
    assert r == represent(c, [0, 3])['residual']


def test_completion_scoring():
    class Reader:
        t = type('Tokenizer', (), {'decode': lambda _, ids: 'Paris\nextra'[:len(ids)]})()

        def result(self, words, probs):
            return dict(answer='Paris\nextra', tokens=list(range(11)), logp=probs, ended=False)
    out = result(Reader(), None, [-.5]*6 + [-3]*5)
    assert out['finished'] and out['text']=='Paris' and out['confidence']==-.5


def test_validation_and_selector():
    c = example()
    seq = [dict(pair=[2,7], text=x, finished=True, confidence=-1.)
           for x in ('Boston', 'Lisbon', 'Lisbon')]
    assert select(c,seq,np.array([1.,0.,1.,1.,0.])) == 1
    for q in ['', '<|im_end|>', None]:
        with pytest.raises(ValueError):
            validate(dict(c,question=q))
    with pytest.raises(ValueError):
        validate(dict(c,docs=c['docs'][:-1]))


def test_runtime_supplies_pair_to_selector(monkeypatch):
    import origami.inquiry.synthesis_runtime as runtime
    from types import SimpleNamespace
    monkeypatch.setattr(runtime, 'pair', lambda c,w: [2,7])
    monkeypatch.setattr(runtime, 'direct', lambda *args: [101])
    monkeypatch.setattr(runtime, 'condition', lambda *args: [102])
    monkeypatch.setattr(runtime, 'result', lambda reader,y,p: dict(
        text='Lisbon', confidence=-.1, finished=True))
    fake = SimpleNamespace(t=None, generate=lambda prompts: ([1]*3,[0]*3,None))
    monkeypatch.setattr(runtime, 'Frozen', lambda m,t: fake)
    spec = dict(bank=['forward','quote','residual_resolve'],weights=[1,0,1,0,0])
    obj = runtime.FrozenSynthesis(None,None,[],dict(options={'residual':spec}))
    out = obj.answer(example(), 'residual')
    assert out['positions']==711
    assert out['binding']['pivot']=='Lantern Season'
    assert all(a['pair']==[2,7] for a in out['candidates'])
