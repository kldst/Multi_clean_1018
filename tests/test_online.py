"""multismpl.tto.online on synthetic candidates: identity kept through a ranking flip, a depth spike is hidden (not
drawn, no swap), a persistent offset is re-anchored, a ghost (silhouette in too few views) is never chosen."""
import numpy as np

from multismpl.tto.online import track_sequence

F, C, V, G = 20, 3, 4, 64


def blob(x0):
    m = np.zeros((V, G, G), np.uint8)
    m[:, 4:60, x0:x0 + 20] = 255                              # > 300 px: counts as a view with a silhouette
    return m


def scene():
    pose = np.zeros((F, C, 72), np.float32)
    trans = np.zeros((F, C, 3), np.float32)
    trans[:, 0] = [-1., 0, 4]; trans[:, 1] = [1., 0, 4]; trans[:, 2] = [0., 0, 6]
    pose[:, :, 3] = np.arange(C)[None]                       # tag: body pose element 3 = which person
    masks = np.zeros((F, C, V, G, G), np.uint8)
    masks[:, 0], masks[:, 1] = blob(2), blob(40)
    masks[:, 2, :1] = blob(21)[:1]                            # ghost: one view only
    pres = np.tile([0.9, 0.8, 0.95], (F, 1)).astype(np.float32)
    pres[10:] = [0.8, 0.9, 0.95]                              # ranking flips
    return dict(cand_pose=pose, cand_beta=np.zeros((F, C, 10), np.float32), cand_trans=trans, cand_presence=pres,
                cand_slots=np.tile(np.arange(C), (F, 1)), slots=np.tile([0, 1], (F, 1)), cand_masks=masks,
                pose=np.zeros((F, 2, 72), np.float32))


def ident(r):
    return r['choice']


def test_identity_and_ghost():
    r = track_sequence(scene(), 2, gauge=True)
    ch = ident(r)
    assert (ch != 2).all()
    assert (ch == ch[0]).all() and set(ch[0]) == {0, 1}
    assert not r['dropped'].any()


def test_depth_spike_hidden_then_back():
    d = scene()
    d['cand_trans'][8, 0, 2] += 0.8                           # person 0 cut off: network depth jumps for 1 frame
    r = track_sequence(d, 2, gauge=True)
    p = int(np.nonzero(r['choice'][0] == 0)[0][0])
    assert r['choice'][8, p] == 0 and r['hidden'][8, p] and r['dropped'][8, p]
    assert not r['dropped'][9:, p].any()
    assert (r['choice'][:, p] == 0).all()


def test_persistent_offset_reanchored():
    d = scene()
    d['cand_trans'][6:, 0, 2] += 0.8                          # offset stays
    r = track_sequence(d, 2, gauge=True, reanchor=5)
    p = int(np.nonzero(r['choice'][0] == 0)[0][0])
    assert r['hidden'][6:10, p].all()
    assert not r['dropped'][10:, p].any()
    assert np.allclose(r['anchor'][-1, p], [-1, 0, 4.8], atol=1e-5)
