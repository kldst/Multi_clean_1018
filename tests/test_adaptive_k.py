"""Adaptive-K (multismpl.inference.adaptive_k) on synthetic frames: identity kept when the network reorders its slots,
a weak duplicate of a person is not chosen as a second person, the one-person rule ignores a more confident bystander
far from the subject, and tracks_from_fixed keeps the inference's order."""
import numpy as np

from multismpl.inference.adaptive_k import AdaptiveK, AdaptiveTop1

Q, V, G = 20, 4, 32


def _frame(rng, people, presence, beta):
    """Slots 0..len(people)-1 hold the people (in the given order), the rest are weak random ghosts."""
    x = rng.normal(0, 3, (Q, 3)) + 10.
    b = rng.normal(0, 1, (Q, 10))
    p = np.full(Q, 0.02)
    fg = np.zeros((Q, V, G, G), bool)
    for k, (pos, pr, bt, box) in enumerate(zip(people, presence, beta, ((2, 12), (18, 28)))):
        x[k], p[k], b[k] = pos, pr, bt
        fg[k, :, box[0]:box[1], box[0]:box[1]] = True
    return p, x, b, fg


def test_identity_survives_a_slot_reorder():
    rng = np.random.default_rng(0)
    pos = np.array([[0., 0., 3.], [1., 0., 3.]])
    beta = rng.normal(0, 1, (2, 10))
    ak = AdaptiveK(2)
    p, x, b, fg = _frame(rng, pos, [.9, .8], beta)
    first = ak.step(p, x, b, fg)
    assert sorted(first) == [0, 1]
    order = [int(k) for k in first]
    # next frame: the network lists the two people in the opposite slots
    p, x, b, fg = _frame(rng, pos[::-1] + .01, [.8, .9], beta[::-1])
    q = ak.step(p, x, b, fg)
    # track i must follow the same person: its slot now holds the other index
    assert [int(k) for k in q] == [1 - order[0], 1 - order[1]]


def test_weak_duplicate_is_not_a_second_person():
    rng = np.random.default_rng(1)
    pos = np.array([[0., 0., 3.], [1.5, 0., 3.]])
    beta = rng.normal(0, 1, (2, 10))
    ak = AdaptiveK(2)
    p, x, b, fg = _frame(rng, pos, [.9, .9], beta)
    ak.step(p, x, b, fg)
    p, x, b, fg = _frame(rng, pos, [.9, .4], beta)       # person 1 is unsure: every slot may compete
    x[2], p[2], b[2], fg[2] = pos[0] + .05, .45, beta[0], fg[0]    # a weak copy of person 0
    q = ak.step(p, x, b, fg)
    assert sorted(int(k) for k in q) == [0, 1]
    assert ak.open == 1


def test_single_rule_ignores_a_far_confident_bystander():
    rng = np.random.default_rng(2)
    beta = rng.normal(0, 1, (1, 10))
    tr = AdaptiveTop1()
    subject = np.array([[0., 0., 3.]])
    for t in range(5):
        p, x, b, fg = _frame(rng, subject + .01 * t, [.9], beta)
        assert list(tr.step(p, x, b, np.arange(4), fg[:4])) == [0]
    p, x, b, fg = _frame(rng, subject + .05, [.6], beta)
    x[1], p[1], b[1] = [2.5, 0., 3.], .95, rng.normal(0, 1, 10)   # bystander 2.5 m away, more confident
    q = tr.step(p, x, b, np.arange(4), fg[:4])
    assert not tr.direct_top1 and list(q) == [0]


def test_tracks_from_fixed_keeps_the_order():
    from multismpl.tto.tracking import tracks_from_fixed
    n, P = 3, 2
    d = {'pose': np.zeros((n, P, 72), np.float32), 'beta': np.zeros((n, P, 10), np.float32),
         'trans': np.arange(n * P * 3, dtype=np.float32).reshape(n, P, 3),
         'masks': np.zeros((n, P, V, G, G), np.uint8), 'slots': np.array([[3, 7], [7, 3], [3, 7]]),
         'E': np.tile(np.eye(4)[:3], (V, 1, 1))}
    tr = tracks_from_fixed(d, n)
    assert (tr.perm == np.arange(P)).all() and not tr.ambiguous.any() and not tr.missing.any()
    np.testing.assert_allclose(tr.pelvis, d['trans'], atol=1e-6)        # camera 0 = world here


def test_mask_drop_turns_off_a_swallowed_or_bloated_view():
    """Stage-A mask-area check (multismpl.tto.fit.SequenceFit.mask_drop_keep): a view whose mask suddenly shrinks
    below half of its running median is turned off; with the symmetric check also one that suddenly doubles."""
    from types import SimpleNamespace
    import torch
    from multismpl.tto.fit import SequenceFit
    n, P, V = 60, 1, 3
    masks = np.zeros((n, P, V, G, G), np.uint8)
    masks[..., 8:24, 8:24] = 255                                    # 256 px in every view
    masks[30, 0, 1] = 0
    masks[30, 0, 1, 8:14, 8:24] = 255                               # view 1 shrinks to 96 px at frame 30
    masks[45, 0, 2, 2:30, 2:30] = 255                               # view 2 grows to 784 px at frame 45
    for sym, grown_off in ((False, False), (True, True)):
        me = SimpleNamespace(opt=SimpleNamespace(mask_drop=.5, mask_drop_win=101, mask_drop_sym=sym), dev='cpu', n=n)
        keep = SequenceFit.mask_drop_keep(me, masks).numpy()
        assert keep[30, 0, 1] < 1 and keep[30, 0, 0] == 1           # only the shrunk view, spread over nearby frames
        assert keep[0, 0, 1] == 1 and keep[29, 0, 1] < 1 and keep[38, 0, 1] == 1
        assert (keep[45, 0, 2] < 1) == grown_off
