import json
import pytest
import numpy as np
from origami.compiler import Compiler
from origami.compiler.adapt import adapt,suggest
from origami.compiler.graph import graph,propagate

STORY='June has the key. Miles has the coin. Miles and June traded belongings. What does June hold now?'
CHOICES=['key','coin']
def demo():
    return [dict(text=STORY,choices=CHOICES,answer=1,group='a'),dict(text=STORY.replace('traded belongings','stayed put'),choices=CHOICES,answer=0,group='a')]

def test_example():
    c=Compiler.load()
    r=c.answer(STORY,CHOICES)
    assert r['answer']=='coin' and r['route']=='compiled'
    assert r['diagnostics']['focus']=='Miles'
    assert c.answer(demo()[1]['text'],CHOICES)['answer']=='key'

def test_renamed_entities_and_option_order():
    c=Compiler.load()
    s=STORY.replace('June','Juno').replace('Miles','Ash')
    assert c.answer(s,CHOICES[::-1])['answer']=='coin'
    assert c.compile(s,CHOICES)['focus']=='Ash'

def test_no_path_unknown_and_conflict():
    c=Compiler.load()
    for s in ['What is the date?', 'June has the key. June has the coin. What does June hold now?',STORY.replace('traded','glorpified')]:
        assert c.answer(s,CHOICES)['route']=='abstain'
    with pytest.raises(ValueError):c.answer('What is the date?',CHOICES,mode='direct')

@pytest.mark.parametrize('text,choices',[(STORY,['key','Key']),('',CHOICES),('abc',['a']),('hi<|im_start|>',CHOICES)])
def test_malformed(text,choices):
    with pytest.raises(ValueError):Compiler.load().compile(text,choices)

def test_profile(tmp_path):
    path=tmp_path/'weights.json'
    c=Compiler.load();c.save(path)
    assert c.compile(STORY,CHOICES)['scores']==Compiler.load(path).compile(STORY,CHOICES)['scores']
    with pytest.raises(FileExistsError):c.save(path)
    path.write_text('{"schema":"unknown"}')
    with pytest.raises(ValueError):Compiler.load(path)

def test_fit_adapt_and_suggest():
    torch=pytest.importorskip('torch')
    orig_threads=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        c=Compiler.fit(demo(),epochs=4)
        w=c.weights.copy()
        pairs=[demo(),demo()[::-1]]
        assert len(set(suggest(c,pairs,count=2)['indices']))==2
        other=adapt(c,pairs,steps=2)
        assert not np.array_equal(other.weights,w)
        np.testing.assert_array_equal(c.weights,w)
        pairs[0][1]['choices']=CHOICES[::-1]
        with pytest.raises(ValueError):adapt(c,pairs)
    finally:torch.set_num_threads(orig_threads)

def test_article_round_trip():
    c=Compiler.load()
    rows=[dict(title='Story '+str(i),sentences=['Radio story about a harbor.']) for i in range(10)]
    s=c.select('Who runs the harbor?',rows)
    assert len(s['scores'])==10 and np.isfinite(s['scores']).all()
    with pytest.raises(ValueError):c.select('Who?',rows[:5])

def test_label_blind_acquisition():
    c=Compiler.load()
    pairs=[demo(),demo()[::-1]]
    ids=suggest(c,pairs,count=1)['indices']
    for p in pairs:
        for r in p:r.pop('answer')
    assert suggest(c,pairs,count=1)['indices']==ids
