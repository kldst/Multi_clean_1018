"""Adaptive-K: causal per-frame choice of which of the Q = 20 network slots are the P people (thesis Sec. 4.1).

No camera parameters, no ground truth. Every sequence gets one tracker; call step() once per frame, in order.

  AdaptiveK(P)    P >= 2 people. First frame: Top-P (presence + 3D NMS, 0.25 m). Later frames: when every Top-P slot has
                  presence >= CONF only slots with presence >= POOL compete, otherwise all slots. Per track and slot a
                  cost (shape, position, presence, mask support, mask overlap with the track's previous mask); the P slots
                  are chosen jointly with a W penalty for a confident Top-P slot nobody represents, for every duplicate
                  pair and for a needless switch to a weak copy of the same person (assignment + local search).
  AdaptiveTop1()  one person. Top-1 directly when its presence >= 0.7 and it is <= 0.2 m from the previous choice,
                  otherwise the same per-slot cost over all slots, using the masks of C mask-ranked candidates.

Both keep: a shape template (per-dimension median of the first 30 chosen betas), an EMA of the chosen pelvis (rate 0.08),
the previous frame's mask of every track (every 4th pixel).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from multismpl.eval.protocols.common import topk_nms3d

W, NEAR, IOU, CONF, POOL = 6., .25, .4, .5, .3


class AdaptiveK:
    def __init__(self, people):
        assert people > 1, 'AdaptiveK is the multi-person rule; use AdaptiveTop1 for one person'
        self.P, self.last, self.templates, self.prev, self.open = people, None, [], [None] * people, 0

    def step(self, p, x, b, fg):
        """p (Q,) presence, x (Q,3) pelvis (camera-0 metres), b (Q,10) betas, fg bool (Q,V,H,W) masks of every slot.
        Returns the slot of every track (P,)."""
        Q, P = len(p), self.P
        top = np.asarray(topk_nms3d(p, x, P))
        sil = fg[:, :, ::4, ::4].reshape(Q, fg.shape[1], -1)
        if self.last is None:
            q = top
        else:
            c = 5 * np.linalg.norm(b - self.ref[:, None], axis=-1) + 6 * np.linalg.norm(x - self.center[:, None], axis=-1)
            c = c + np.minimum(-np.log(p.clip(1e-5, 1)), 2) + 1.25 * np.maximum(2 - (fg.sum((-2, -1)) > 300).sum(1), 0)
            for i, old in enumerate(self.prev):
                un = (sil | old).sum(-1)
                c[i] += .8 * ((1 - (sil & old).sum(-1) / un.clip(1)) * (un > 0)).sum(1) / (un > 0).sum(1).clip(1)
            if p[top].min() >= CONF:
                c[:, p < POOL] += 1e4
            else:
                self.open += 1
            q = self._joint(c, p, x, top, sil)
        self.q, self.last, self.prev = q, x[q].copy(), [sil[k] for k in q]
        self.center = self.last.copy() if not self.templates else self.center + .08 * (self.last - self.center)
        if len(self.templates) < 30:
            self.templates.append(b[q].copy())
            self.ref = np.median(self.templates, 0)
        return q

    def _joint(self, c, p, x, top, sil):
        Q = len(p)
        near = np.linalg.norm(x[:, None] - x[None], axis=-1) < NEAR
        iou = np.zeros((Q, Q))
        for a in range(Q):
            un = (sil[a] | sil).sum(-1)
            iou[a] = ((sil[a] & sil).sum(-1) / un.clip(1)).sum(1) / (un > 0).sum(1).clip(1)
        same = near | (iou > IOU)
        c = c.copy()
        for i, k in enumerate(self.q):                         # needless switch: confident previous slot -> weak slot of the same person
            if p[k] >= CONF:
                m = same[k] & (p < CONF)
                m[k] = False
                c[i, m] += W
        confident = [int(k) for k in top if p[k] >= CONF]
        duplicate = near & (np.minimum(p[:, None], p[None]) < CONF)

        def value(S):
            S = list(S)
            a, j = linear_sum_assignment(c[:, S])
            return (c[:, S][a, j].sum() + W * sum(not same[k, S].any() for k in confident)
                    + W * np.triu(duplicate[np.ix_(S, S)], 1).sum(), np.array(S)[j])
        best = min((value(linear_sum_assignment(c)[1]), value(top)), key=lambda v: v[0])
        while True:                                            # local search: replace one chosen slot at a time
            S = list(best[1])
            new = min((value(S[:i] + [k] + S[i + 1:]) for i in range(self.P) for k in range(Q) if k not in S),
                      key=lambda v: v[0])
            if new[0] >= best[0] - 1e-9:
                return best[1]
            best = new


class AdaptiveTop1:
    """One person. step() takes the masks of C mask-ranked candidate slots only (fg (C,V,H,W), slots (C,))."""

    def __init__(self):
        self.last_position, self.templates, self.prev, self.direct_top1 = None, [], [None], False

    def step(self, p, x, b, slots, fg):
        top = np.asarray(topk_nms3d(p, x, 1))
        sil = fg[:, :, ::4, ::4].reshape(len(slots), fg.shape[1], -1)
        first = self.last_position is None
        # tested against the last chosen pelvis, not the smoothed cost reference
        self.direct_top1 = (not first and p[top[0]] >= .7 and np.linalg.norm(x[top[0]] - self.last_position[0]) <= .20)
        if first or self.direct_top1:
            selected = top
        else:
            cost = 5 * np.linalg.norm(b - self.ref[:, None], axis=-1) + 6 * np.linalg.norm(x - self.center[:, None], axis=-1)
            u = np.minimum(-np.log(p.clip(1e-5, 1)), 2.) + .5
            u[slots] += 1.25 * np.maximum(2 - (fg.sum((-2, -1)) > 300).sum(1), 0) - .5
            cost = cost + u
            for i, old in enumerate(self.prev):
                if old is None:
                    continue
                union = (sil | old).sum(-1)
                loss = (1 - (sil & old).sum(-1) / union.clip(1)) * (union > 0)
                cost[i, slots] += .8 * loss.sum(1) / (union > 0).sum(1).clip(1)
            selected = linear_sum_assignment(cost)[1]
        self.last_position = x[selected].copy()
        self.center = self.last_position.copy() if first else self.center + .08 * (self.last_position - self.center)
        if len(self.templates) < 30:
            self.templates.append(b[selected].copy())
            self.ref = np.median(self.templates, 0)
        self.prev = [sil[np.argmax(slots == q)] if q in slots else None for q in selected]
        return selected
