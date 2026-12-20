import numpy as np
import pytest
from origami.inquiry.compositional import blocks,split,center,validate

def test_all_permutation_slots():
    book=blocks()
    assert book.shape==(6,4,4)
    assert len(set(map(tuple,book.reshape(-1,4))))==24
    for axis in (1,2):
        t=np.sort(book,axis=axis)
        assert (np.moveaxis(t,axis,-1)==np.arange(4)).all()

def test_training_and_novel_bijections():
    for i,cards in enumerate(split()):
        for r in cards.reshape(-1,4):
            parity=sum(r[j]>r[k] for j in range(4) for k in range(j+1,4))%2
            assert parity==int(i>0)

def test_nuisance_cancellation():
    rng=np.random.default_rng(56)
    r=rng.normal(size=(3,4,4,4))
    noisy=r+rng.normal(size=(3,4,1,4))+rng.normal(size=(3,1,4,4))
    np.testing.assert_allclose(center(r),center(noisy),atol=1e-12)
    np.testing.assert_allclose(center(center(r)),center(r),atol=1e-12)
    target=np.eye(4)[blocks()]
    np.testing.assert_allclose(center(target),target-.25)

def test_repeat_destinations_allowed():
    assert validate([0,0,3,1])==(0,0,3,1)
    for bad in [[0,1],[0,1,2,4],[False,1,2,3],[1,2,3,-1]]:
        with pytest.raises(ValueError):validate(bad)

def test_global_match_and_composition():
    from origami.inquiry.relation_bank import RelationBank, infer_card
    a=np.array([[1,0,0,0],[.9,.8,0,0],[0,0,1,0],[0,0,0,1]])
    diag=infer_card(a,one_to_one=True)
    assert diag.destinations==(0,1,2,3)
    assert diag.local_collisions==1 and diag.changed_slots==(1,)
    assert infer_card(a,one_to_one=False).destinations==(0,0,2,3)
    b=RelationBank(((0,2,1,3),(1,2,3,0)))
    assert b.follow('red')['answer']=='blue'
    assert b.compile()['mapping']['red']=='blue'
    assert RelationBank(tuple(reversed(b.cards))).follow('red')['answer']=='green'
    assert RelationBank(((0,0,2,3),(0,1,0,3))).compile()['distinct_per_stage']==[3,2]


def test_text_bank_local_example():
    from origami.inquiry.relation_bank import RelationBank
    enc=lambda text:np.eye(4)[[int(i) for i in text]]
    bank=RelationBank.from_text([(['0','1','2','3'],['2','0','1','3'])],one_to_one=True,encoder=enc)
    assert bank.cards==((1,2,0,3),)
    assert bank.evidence[0].score_gap==2.
