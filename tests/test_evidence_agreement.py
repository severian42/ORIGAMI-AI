import numpy as np
from origami.evidence_agreement import agreement


def test_unanimity_and_neural_veto():
    scores=np.array([[[0,3,1],[0,2,0],[0,2,3]],[[0,2,1],[0,0,2],[0,2,4]]])
    valid=np.ones((3,3),bool)
    j,m=agreement(scores,valid)
    np.testing.assert_array_equal(j,[1,1,2])
    np.testing.assert_array_equal(m,[2,-np.inf,3])
    probes=scores.transpose(1,2,0).copy()
    probes[2,2,1]=0
    _,m=agreement(scores,valid,probes)
    np.testing.assert_array_equal(m,[2,-np.inf,-np.inf])
