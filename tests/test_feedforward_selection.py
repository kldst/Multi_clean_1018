"""Feed-forward score selection (multismpl.eval.common.feedforward_selection): top-2 + 3D NMS from the every-slot
arrays, the stored-selection fallback, and the refusal when neither can be shown to be top-2 + NMS."""
import numpy as np
import pytest

from multismpl.eval.common import feedforward_selection


def _npz(stored):
    F, Q = 3, 5
    rng = np.random.default_rng(0)
    pres = np.tile(np.array([0.9, 0.8, 0.7, 0.1, 0.05]), (F, 1))
    trans = rng.normal(size=(F, Q, 3))
    trans[:, 1] = trans[:, 0] + 0.1                       # slot 1 duplicates slot 0 -> NMS keeps slots 0 and 2
    d = {'all_presence': pres, 'all_trans': trans, 'all_pose': rng.normal(size=(F, Q, 72)),
         'all_beta': rng.normal(size=(F, Q, 10))}
    s = np.tile(np.array(stored), (F, 1))
    fr = np.arange(F)[:, None]
    d.update(slots=s, pose=d['all_pose'][fr, s], beta=d['all_beta'][fr, s], trans=trans[fr, s])
    return d


def test_top2nms_from_every_slot():
    d = _npz([0])                                         # a single-person (P = 1) stored selection
    pose, beta, trans = feedforward_selection(d, 'top2nms')
    assert pose.shape[1] == 2
    np.testing.assert_array_equal(trans, d['all_trans'][:, [0, 2]])
    assert feedforward_selection(d, 'stored')[0].shape[1] == 1


def test_stored_fallback_and_refusal():
    d = _npz([0, 2])
    for k in ('all_pose', 'all_beta'):
        del d[k]
    np.testing.assert_array_equal(feedforward_selection(d, 'top2nms')[2], d['trans'])   # verified against all_presence
    d = _npz([0, 1])                                      # plain top-2 (no NMS)
    for k in ('all_pose', 'all_beta'):
        del d[k]
    with pytest.raises(ValueError):
        feedforward_selection(d, 'top2nms')
