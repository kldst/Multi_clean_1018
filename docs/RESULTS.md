# Results

All numbers in mm (lower is better). Within one table every method is scored by the same evaluator on the same frames
and cameras; protocols differ between benchmarks, so do not compare across tables.

- **SMPL-22**: SMPL J_regressor on SMPL-topology vertices (SMPL-X → SMPL mapping), body joints 0–21, rooted on joint 0.
- **H36M-14**: J_regressor_h36m → 14 joints. Rooted on the regressed H36M pelvis (Dance, singles, Harmony4D) or on the
  SMPL-X kinematic joint 0 (CHI3D, as MV4DHMR `test.py`).
- **PA-**: after a similarity (Umeyama) alignment. **Transl**: pelvis position error.
- **Ours**: checkpoint `nano4` (trained on MAMMA synthetic and Harmony4D only; never on CHI3D), 4 views, T = 3.
  **+ TTO** uses the calibrated cameras, as do all multi-view methods below.
- **Network row**: per frame the 2 most present slots with 3D NMS (0.25 m), each GT person matched to the nearest
  prediction (Hungarian, per frame; no identity across frames). The same on every dataset, singles included (one GT
  person, matched to the nearer of the two). `--select stored` scores the tracking's own selection instead.
- **Pipeline**: top-k slots per frame -> Joint Candidate Tracking (JCT) -> TTO, the same on every
  dataset (`scripts/run_benchmark.sh`, `multismpl.tto.run` defaults). `LEGACY=1 scripts/run_benchmark.sh` runs the
  earlier per-dataset tracker instead (TTO, slot tracker: dance 41.72, CHI3D 44.35 gated, singles 49.44; Harmony4D
  45.77 SMPL-22).
- Our rows were produced with this repository on the dataset copies of this machine (MAMMA: `videos/` downloads).
  The singles network row is scored on the same `videos/` inference the TTO row starts from.

## MAMMA Dance — 18 sequences, 12 462 person-frames, 4 views (IOI_01/05/09/13)

Hungarian matching on the world H36M pelvis, no gate, every GT person scored.

| Method | SMPL-22 | SMPL-22 PA | H36M-14 | H36M-14 PA |
|---|---|---|---|---|
| Ours, network | 54.94 | 39.28 | 61.02 | 41.35 |
| **Ours + TTO** | 41.72 | 30.60 | 47.91 | 32.67 |
| MAMMA official pipeline (YOLO+SAM2 with epipolar matching → MammaNet → multi-view SMPL-X fit, official preset), same 4 views | **34.08** | **26.61** | **38.92** | **26.91** |
| HeatFormer (GT boxes / person count / association) | 67.96 | 42.15 | 73.13 | 41.58 |
| MV4DHMR, 4 views | 75.00 | 47.01 | 81.35 | 51.49 |
| MV4DHMR, 8 views | 51.87 | 34.38 | 61.08 | 37.86 |

## CHI3D s04 — 127 sequences, 13 034 person-frames, MV4DHMR `test.py` protocol

4 cameras, every 3rd frame, camera-0 coordinates, greedy PVE matching, 500 mm gate (test.py default). Other methods:
Table 2 of Li et al., *Training-free Multi-view 4D Human Motion Reconstruction* (WACV 2026), methods not fine-tuned on
CHI3D unless marked (‡: adapted to multi-view and fine-tuned on CHI3D by Li et al.).

| Method | Fine-tune | Multi-view | MPJPE | PA-MPJPE | Transl |
|---|---|---|---|---|---|
| CLIFF | ✓ | No | 76.4 | 45.9 | 375.9 |
| TRACE | ✓ | No | 75.9 | 49.7 | 236.3 |
| Dual-Human | ✓ | No | 71.9 | 47.8 | 228.5 |
| SA-HMR | ✗ | No | N/A | N/A | N/A |
| Multi-HMR | ✗ | No | 85.3 | 56.7 | 194.4 |
| MV4DHMR (Li et al.) | ✗ | Yes | 62.0 | 44.2 | 34.3 |
| HeatFormer ‡ | ✓ | Yes | 57.3 | 41.5 | 49.4 |
| MV4DHMR (Li et al.), fine-tuned | ✓ | Yes | **44.0** | 32.6 | **20.6** |
| Ours, network | ✗ | Yes | 57.82 | 34.13 | 234.35 |
| **Ours + TTO** | ✗ | Yes | 44.44 | **29.40** | 28.16 |

## MAMMA singles — 22 sequences, 22 188 frames, one person

Gendered GT, no gate. Network row: top-2 + 3D NMS, the GT person matched to the nearer slot; TTO tracks with JCT.

| Method | SMPL-22 | SMPL-22 PA | H36M-14 | H36M-14 PA |
|---|---|---|---|---|
| Ours, network | 61.69 | 43.60 | 67.35 | 44.93 |
| **Ours + TTO** | **48.49** | 36.29 | **53.66** | 37.81 |
| HeatFormer (GT boxes / person count / association) | 53.78 | **34.84** | 56.34 | **34.96** |
| MV4DHMR, 4 views | 122.34 | 59.15 | 139.35 | 65.28 |

## Harmony4D test — 1 429 scored frames, two people in close contact

`eval_h4d_nano.py` protocol: last frame of every 10th clip, camera-0 coordinates, Hungarian on PVE, one fixed set of
4 cameras per sequence (the same for every method).

| Method | SMPL-22 | SMPL-22 PA | H36M-14 | H36M-14 PA | PVE | Transl | H36M-14, 500 mm gate | recall (gated) |
|---|---|---|---|---|---|---|---|---|
| Ours, network | 56.91 | 39.26 | 63.54 | 41.56 | 74.14 | 108.0 | 60.72 | 98.8% |
| **Ours + TTO** | **44.28** | **32.41** | **50.57** | **34.94** | **58.94** | **49.9** | **49.33** | 99.7% |
| MAMMA official pipeline, GT boxes / person count / association | 48.31 | 35.84 | 54.18 | 37.74 | 65.21 | 57.60 | – | – |
| MAMMA official pipeline (YOLO detection) | 205.89 | 112.92 | 235.36 | 121.59 | 261.63 | 2655.3 | – | – |

## Reproducing

```bash
OUT=outputs/<benchmark> scripts/run_benchmark.sh dance|singles|chi3d|harmony4d
```

Our numbers above were produced with this repository (2026-10-24). Other methods' rows come from the evaluations
listed with each table (same evaluator, frames and cameras).
