"""Frame-by-frame tracking without cameras or TTO ("online JCT", trust variant).

Use it when the network's per-frame top-k selection is not good enough (people cut off by the crops, duplicates,
bystanders, objects taken for people), and you cannot or do not want to use calibrated cameras, the offline JCT
(it looks at the whole sequence) or TTO. Frame t is decided from frames <= t only, so it runs live.

  python -m multismpl.tto.online --infer <infer_dir> --out <out_dir> [--people P]

Input  <infer_dir>/<seq>.npz from multismpl.inference.* run with --candidates C (cand_pose, cand_beta, cand_trans,
       cand_presence, cand_slots, cand_masks, slots; E only to express the output in the world frame).
Output <out_dir>/<seq>.npz with the keys of multismpl.tto.run (so every evaluator's --kind fit reads it):
  pose (F,P,72)  beta (F,P,10)  anchor (F,P,3) pelvis  init_* (= the same, nothing is fitted)
  dropped (F,P)  person not drawn this frame (holds the last drawn body)
  hidden (F,P)   of those: linked by the silhouette, but the network's 3D position was not trusted
  choice (F,P)   candidate index per track, -1 = none          ms_per_frame (F,)

Positions are the network's own pelvises in the camera-0 gauge; camera 0's extrinsics (a rigid motion: distances
unchanged) are applied only to the output, and --gauge skips even that. No triangulation, no intrinsics.

Per frame t, P tracks:
  1. ghosts   a candidate is usable when it has a silhouette (> 300 px) in at least half of the views;
              r' = max(presence, view support) when presence >= 0.1, else presence
  2. groups   usable candidates in presence order; each joins the one existing group it duplicates best
              (mean silhouette IoU > 0.1, > 0.3 when both are top-k slots, or pelvises < 0.25 m apart when not both
              top-k), else starts a group. Not transitive: two people never merge through a third candidate.
  3. link     Hungarian, tracks x groups, miss cost 8. For track k:
                g_k = 0.35 m + 0.05 m * (t - t_k - 1)          t_k: frame of the last trusted position x_k
                c   = min(|x - x_k|, 0.35 m) / 0.1 m + 4 (1 - IoU(M, M_k)) - log r'
                allowed when |x - x_k| <= g_k  OR  IoU(M, M_k) >= 0.5
              (|x - x_k|: nearest group member; IoU: best member against the track's last silhouette M_k)
              re-acquire: a track missed >= 2 frames may take a clear candidate (support >= 0.75, presence >= 0.3)
              at any distance, c = 4 - log r'.  A track never seen yet: c = 4 - log r'.
  4. member   inside the group, a member within g_k if any (most views + IoU), else the best-IoU member
  5. trust    within g_k                -> drawn, x_k <- x, t_k <- t
              linked by silhouette only -> same person, 3D not trusted: not drawn, x_k kept, only M_k updated
              5 such frames in a row whose positions agree (< 0.35 m) -> the network settled on a new position:
              trusted again (re-anchor)
  6. a track left unmatched may take a leftover member of a used group whose silhouette overlaps every picked
     one by <= 0.3 (two people standing close end up in one group)
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import multismpl.paths  # noqa: F401
from multismpl.body.body_model import gauge_to_world


def mask_iou(a, b):
    """Mean-over-views silhouette IoU. a (V,N) bool, b (M,V,N) bool -> (M,)."""
    inter, union = (a[None] & b).sum(-1), (a[None] | b).sum(-1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0).mean(-1)


class OnlineTracker:
    def __init__(self, d, P, jump_m=0.35, w_motion=0.10, w_iou=4.0, miss_cost=8.0, gap_speed=0.05, dup_m=0.25,
                 dup_iou=0.1, dup_iou_topk=0.3, link_iou=0.5, reacquire_cap=4.0, reanchor=5,
                 min_presence_boost=0.1, split_iou=0.3):
        self.d, self.P = d, P
        cm = d['cand_masks']
        n, C, V = cm.shape[:3]
        _, self.pos = gauge_to_world(d['cand_pose'], d['cand_trans'], np.eye(3, 4))   # camera-0 gauge pelvis
        self.fg = (cm >= 128).reshape(n, C, V, -1)
        self.support = (self.fg.sum(-1) > 300).mean(-1)
        self.usable = self.support >= 0.5
        raw = d['cand_presence']
        pres = np.where(self.usable & (raw >= min_presence_boost), np.maximum(raw, self.support), raw)
        self.unary = -np.log(np.clip(pres, 1e-4, 1))
        self.clear = (self.support >= 0.75) & (raw >= 0.3)
        self.topk = (d['cand_slots'][:, :, None] == d['slots'][:, None, :]).any(-1)
        self.order = raw + 2.0
        self.k = dict(jump_m=jump_m, w_motion=w_motion, w_iou=w_iou, miss_cost=miss_cost, gap_speed=gap_speed,
                      dup_m=dup_m, reacquire_cap=reacquire_cap)
        self.dup_iou, self.dup_iou_topk, self.link_iou = dup_iou, dup_iou_topk, link_iou
        self.reanchor, self.split_iou = reanchor, split_iou
        self.last_f = np.full(P, -10 ** 6)
        self.last_mask = [None] * P
        self.xhat = [None] * P                      # last trusted position
        self.t_rel = np.full(P, -10 ** 6)           # its frame
        self.run = [[] for _ in range(P)]           # current run of silhouette-linked, untrusted frames

    def gate(self, p, f):
        return self.k['jump_m'] + self.k['gap_speed'] * (f - self.t_rel[p] - 1)

    def groups(self, f):
        G, rep = [], []
        for c in np.argsort(-self.order[f]):
            if not self.usable[f, c]:
                continue
            best, bs = None, 0.
            for gi, r in enumerate(rep):
                both = self.topk[f, c] and self.topk[f, r]
                iou = mask_iou(self.fg[f, c], self.fg[f, r][None])[0]
                near = np.linalg.norm(self.pos[f, c] - self.pos[f, r]) < self.k['dup_m'] and not both
                if (iou > (self.dup_iou_topk if both else self.dup_iou) or near) and iou + near >= bs:
                    best, bs = gi, iou + near
            if best is None:
                G.append([c]); rep.append(c)
            else:
                G[best].append(c)
        return G

    def _update(self, p, f, pick, ok):
        self.last_f[p], self.last_mask[p] = f, self.fg[f, pick]
        if not ok:
            x, r = self.pos[f, pick], self.run[p]
            if r and (r[-1][0] != f - 1 or np.linalg.norm(x - r[-1][1]) > self.k['jump_m']):
                r.clear()
            r.append((f, x))
            ok = len(r) >= self.reanchor
        if ok:
            self.xhat[p], self.t_rel[p] = self.pos[f, pick], f
            self.run[p] = []
        return ok

    def step(self, f):
        """Frame f -> choice (P,) candidate index or -1, trusted (P,) bool (draw it)."""
        k, P = self.k, self.P
        G = self.groups(f)
        choice, trusted = np.full(P, -1), np.zeros(P, bool)
        if not G:
            return choice, trusted
        cost = np.full((P, len(G)), np.inf)
        for p in range(P):
            for gi, mem in enumerate(G):
                mem = np.asarray(mem)
                un = self.unary[f, mem].min()
                if self.xhat[p] is None:
                    cost[p, gi] = k['w_iou'] + un
                    continue
                g = self.gate(p, f)
                dist = np.linalg.norm(self.pos[f, mem] - self.xhat[p], axis=-1).min()
                iou = mask_iou(self.last_mask[p], self.fg[f, mem]).max()
                if dist <= g or iou >= self.link_iou:
                    cost[p, gi] = min(dist, k['jump_m']) / k['w_motion'] + k['w_iou'] * (1 - iou) + un
                elif f - self.last_f[p] >= 2 and self.clear[f, mem].any():
                    cost[p, gi] = k['reacquire_cap'] + un
        big = np.concatenate([np.where(np.isfinite(cost), cost, 1e6),
                              np.where(np.eye(P, dtype=bool), k['miss_cost'], 1e6)], 1)
        for p, j in zip(*linear_sum_assignment(big)):
            if j >= len(G) or big[p, j] >= 1e5:
                continue
            mem = np.asarray(G[j])
            if self.xhat[p] is None:
                pick = mem[np.argmax(self.support[f, mem] + 1e-3 * self.d['cand_presence'][f, mem])]
                ok = True
            else:
                g = self.gate(p, f)
                dd = np.linalg.norm(self.pos[f, mem] - self.xhat[p], axis=-1)
                iou = mask_iou(self.last_mask[p], self.fg[f, mem])
                near = dd <= g
                sel = np.nonzero(near)[0] if near.any() else np.arange(len(mem))
                pick = mem[sel[np.argmax(self.support[f, mem[sel]] + iou[sel])]]
                ok = bool(near.any())
                if not ok and f - self.last_f[p] >= 2 and self.clear[f, mem].any() and iou.max() < self.link_iou:
                    ok = True                                   # re-acquired: start afresh there
            choice[p], trusted[p] = pick, self._update(p, f, pick, ok)
        for p in np.nonzero(choice < 0)[0]:                     # second pass: two people sharing one group
            if self.xhat[p] is None:
                continue
            picked = choice[choice >= 0]
            g = self.gate(p, f)
            best, bc = None, k['miss_cost']
            for mem in G:
                for c in mem:
                    if c in picked or (len(picked) and mask_iou(self.fg[f, c], self.fg[f, picked]).max() > self.split_iou):
                        continue
                    dist = np.linalg.norm(self.pos[f, c] - self.xhat[p])
                    iou = mask_iou(self.last_mask[p], self.fg[f, c][None])[0]
                    if dist <= g or iou >= self.link_iou:
                        cc = min(dist, k['jump_m']) / k['w_motion'] + k['w_iou'] * (1 - iou) + self.unary[f, c]
                        if cc < bc:
                            best, bc = c, cc
            if best is not None:
                ok = np.linalg.norm(self.pos[f, best] - self.xhat[p]) <= g
                choice[p], trusted[p] = best, self._update(p, f, best, ok)
        return choice, trusted


def track_sequence(d, P, start=0, end=None, gauge=False, **kw):
    n = len(d['cand_pose'])
    end = n if end is None else min(end, n)
    trk = OnlineTracker(d, P, **kw)
    E0 = np.eye(3, 4) if gauge or 'E' not in d else d['E'][0]
    cpose, cpos = gauge_to_world(d['cand_pose'], d['cand_trans'], E0)
    pose = np.zeros((n, P, 72), np.float32); beta = np.zeros((n, P, 10), np.float32); anc = np.zeros((n, P, 3), np.float32)
    drop = np.ones((n, P), bool); hidden = np.zeros((n, P), bool); chs = np.full((n, P), -1); ms = np.zeros(n)
    for t in range(start, end):
        t0 = time.perf_counter()
        ch, tr = trk.step(t)
        ms[t] = (time.perf_counter() - t0) * 1e3
        chs[t] = ch
        for p in range(P):
            if ch[p] >= 0 and tr[p]:
                pose[t, p], beta[t, p], anc[t, p] = cpose[t, ch[p]], d['cand_beta'][t, ch[p]], cpos[t, ch[p]]
                drop[t, p] = False
            else:
                hidden[t, p] = ch[p] >= 0
                if t > start:
                    pose[t, p], beta[t, p], anc[t, p] = pose[t - 1, p], beta[t - 1, p], anc[t - 1, p]
    return dict(pose=pose, beta=beta, anchor=anc, init_pose=pose, init_beta=beta, init_anchor=anc,
                dropped=drop, hidden=hidden, choice=chs, ms_per_frame=ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--infer', type=Path, required=True, help='inference folder (or one .npz)')
    ap.add_argument('--out', type=Path, required=True, help='output folder')
    ap.add_argument('--sequences', nargs='*', default=None)
    ap.add_argument('--people', type=int, default=0, help='number of tracks (default: slots stored per frame)')
    ap.add_argument('--start', type=int, default=0, help='first frame')
    ap.add_argument('--end', type=int, default=None, help='end frame (exclusive)')
    ap.add_argument('--gauge', action='store_true', help="output in the network's camera-0 gauge, do not read E")
    g = ap.add_argument_group('tracker')
    g.add_argument('--jump', type=float, default=0.35, help='distance limit and distance-cost cap (m)')
    g.add_argument('--link-iou', type=float, default=0.5, help='silhouette IoU that links regardless of distance')
    g.add_argument('--dup-iou-topk', type=float, default=0.3,
                   help='mean silhouette IoU above which two of the network top-k slots are one person')
    g.add_argument('--reanchor', type=int, default=5, help='agreeing silhouette-linked frames before trusting 3D again')
    g.add_argument('--miss-cost', type=float, default=8.0)
    opt = ap.parse_args()
    files = [opt.infer] if opt.infer.suffix == '.npz' else sorted(opt.infer.glob('*.npz'))
    if opt.sequences:
        files = [f for f in files if f.stem in set(opt.sequences)]
    opt.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = opt.out / f.name
        if out.exists():
            continue
        d = dict(np.load(f))
        if 'cand_masks' not in d:
            raise SystemExit(f'{f.name}: needs an inference run with --candidates C')
        P = opt.people or d['pose'].shape[1]
        r = track_sequence(d, P, opt.start, opt.end, opt.gauge, jump_m=opt.jump, link_iou=opt.link_iou,
                           reanchor=opt.reanchor, miss_cost=opt.miss_cost, dup_iou_topk=opt.dup_iou_topk)
        np.savez(out, **r)
        s = slice(opt.start, opt.end)
        print(f'{f.stem[:48]:48s} P={P}  {r["ms_per_frame"][s].mean():.2f} ms/frame  not drawn '
              f'{int(r["dropped"][s].sum())} (3D not trusted {int(r["hidden"][s].sum())})', flush=True)


if __name__ == '__main__':
    main()
