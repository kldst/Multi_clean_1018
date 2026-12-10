# Frame-by-frame tracking without cameras

`multismpl.tto.online` links the network's candidates into person tracks one frame at a time. It uses no calibrated
cameras, no triangulation and no test-time optimisation. Frame t is decided from frames 0..t only, so it can run on a
live stream, at about 4–5 ms per frame on one CPU core.

```bash
python -m multismpl.inference.mamma --out outputs/dance/infer          # any inference module, with --candidates C (default 4)
python -m multismpl.tto.online --infer outputs/dance/infer --out outputs/dance/online [--people P]
python -m multismpl.eval.mamma --dataset dance --kind fit --pred-dir outputs/dance/online --out outputs/dance/eval_online.json
```

The output has the same keys as `multismpl.tto.run`, so every evaluator reads it with `--kind fit`. `init_*` equals
the output, because nothing is fitted. Extra keys:

- `dropped` (F,P): the person is not drawn this frame. The arrays hold the last drawn body.
- `hidden` (F,P): a subset of `dropped`. The track found its person by the silhouette, but did not trust the
  network's 3D position this frame (see below).
- `choice` (F,P): the chosen candidate.
- `ms_per_frame` (F,): the tracker's own time.

Flags:

- `--start` / `--end`: track a sub-range.
- `--gauge`: keep the network's camera-0 gauge instead of reading `E`. This is for inputs with no extrinsics at all.

## When to use it

| Situation | Use |
|---|---|
| Calibrated cameras, offline | `multismpl.tto.run` (JCT + TTO), the most accurate |
| The per-frame top-k selection is good enough | the network output as is |
| Top-k picks wrong people (duplicates, bystanders, objects, people cut off by a crop), and no cameras / no offline pass / no TTO | `multismpl.tto.online` |

The per-frame top-k (2 most present slots + 3D NMS) has three known failure modes:

- It can pick two candidates of the same person, or a ghost or bystander, when the presence ranking flips.
- It has no identity, so tracks swap whenever the ranking changes.
- When a person is cut off in some views, the network's depth for that person jumps by 0.4–1.0 m. A purely
  distance-based tracker then loses them, and may pick up a neighbouring candidate that is half person, half object.

The online tracker fixes these using only what the network already outputs: per-candidate pelvis, presence, and the
silhouette in every view.

## The rule

All positions are the network's own pelvises. Camera 0's extrinsics are a rigid motion, so they do not change
distances; they are applied only to express the output in the world frame.

Per frame t, with P tracks:

1. **Ghosts.** A candidate is usable when it has a silhouette (> 300 px) in at least half of the views.

   Its confidence is r' = max(presence, view support) when presence ≥ 0.1, otherwise presence.
2. **Groups.** The network often splits one person into several candidates, sometimes at different depths. Usable
   candidates are visited in presence order. Each joins the one existing group it duplicates best, or else starts a
   new group. A candidate duplicates a group when either holds:
   - mean silhouette IoU > 0.1, or > 0.3 when both are top-k slots;
   - pelvises < 0.25 m apart, when not both are top-k slots.

   Grouping is not transitive, so two people never merge through a third candidate that overlaps both.
3. **Link.** Hungarian assignment of tracks to groups, with a miss cost of 8. For track k:

   ```
   g_k = 0.35 m + 0.05 m · (t − t_k − 1)          t_k = frame of the track's last trusted position x_k
   c   = min(|x − x_k|, 0.35 m) / 0.1 m  +  4 · (1 − IoU(M, M_k))  −  log r'
   allowed when  |x − x_k| ≤ g_k   or   IoU(M, M_k) ≥ 0.5
   ```

   Here |x − x_k| is the nearest member of the group. IoU is the best member's mean silhouette IoU with M_k, the
   track's last linked silhouette.

   A track missed for ≥ 2 frames may re-acquire a clear candidate (view support ≥ 0.75, presence ≥ 0.3) at any
   distance, at cost 4 − log r'. A track not yet started also pays 4 − log r'.
4. **Member.** Inside the chosen group, take a member within g_k if there is one: the most views plus the best IoU.
   Otherwise take the member with the best IoU.
5. **Trust.**
   - Within g_k: drawn, and x_k ← x, t_k ← t.
   - Linked by the silhouette only: it is the same person, but the network's depth jumped. The track is not drawn,
     x_k stays, and only M_k is updated. When the network's position comes back, the track continues by distance.
   - Re-anchor: 5 consecutive silhouette-linked frames whose positions agree (< 0.35 m apart) mean the network has
     settled on a new position. It is trusted again, and x_k moves there.
6. **Second pass.** A track left unmatched may take a leftover member of a used group, if that member's silhouette
   overlaps every picked candidate by ≤ 0.3. This covers two people standing so close that they fall into one group.

### Why each part is there

| Part | Case it was added for |
|---|---|
| Silhouette link (IoU ≥ 0.5) | A person cut off in two of four views: silhouette IoU with the previous frame 0.76, network pelvis 0.42 m away. A distance-only gate drops the person, and the next frame a half-person-half-object candidate takes the track. |
| Not drawn when only the silhouette links | The silhouette proves identity, not position. Drawing it would make the body jump; storing it would make the next frame compare against a wrong position. |
| Distance cost capped at 0.35 m | Uncapped, a persistent 0.7 m network offset grows with the gate until the cost exceeds the miss cost, and the person is lost for 115 frames (Harmony4D). |
| Re-anchor after 5 frames | If the network's offset is persistent rather than a spike, waiting for it to come back never ends. |
| Non-transitive groups | Union-find grouping chained two real people through a shared ghost, and a track sat on the ghost for 164 frames. |
| Second pass | One person standing right behind another: both in one group, only one track linked. |

## Results

Same inference as the network row in [RESULTS.md](RESULTS.md). The tracker uses no GT, and scoring is unchanged.

MAMMA Dance, 18 sequences, P = 2:

| | SMPL-22 | SMPL-22 PA | H36M-14 | H36M-14 PA |
|---|---|---|---|---|
| Network, top-2 + 3D NMS | 54.84 | 39.32 | 60.82 | 41.44 |
| Online tracker | 54.84 | 39.32 | 60.82 | 41.44 |

Every frame of Dance has exactly two visible people, so both pick the same two candidates.

Harmony4D test, 1 429 frames, P = 2:

| | SMPL-22 | SMPL-22 PA | H36M-14 | H36M-14 PA | PVE | Transl | H36M-14, 500 mm gate | recall |
|---|---|---|---|---|---|---|---|---|
| Network, top-2 + 3D NMS | 56.91 | 39.26 | 63.54 | 41.56 | 74.14 | 108.0 | 60.72 | 98.8% |
| Online tracker | 56.26 | 39.15 | 62.69 | 41.41 | 73.15 | 100.5 | 60.91 | 99.1% |

45 of 2 858 person-frames are not drawn, 31 of them because the 3D position was not trusted. The table scores them
with the last drawn body.

The scores are close because the benchmark scores each frame by matching every GT person to the nearest prediction,
with no identity. The tracker's gain is in what that matching hides: no swaps and no duplicate people. The difference
is clearest on scenes with crops, bystanders and objects.

- An EgoHumans LEGO-assembly clip, 3 people, scored with an external script: H36M-14 100.2 for top-k, 96.3 for the
  online tracker.
- There, the tracker shows no position jump > 20 cm, one wrong person-frame, no duplicates and no swaps.

## Limits

- A track that locks onto a static ghost or a bystander in the first frames keeps it, because only P tracks exist.
- 3D positions are the network's. Without cameras, nothing corrects a consistent depth bias. When cameras are
  available, `multismpl.tto.run` (triangulated JCT + TTO) is more accurate.
