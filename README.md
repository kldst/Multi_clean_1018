# MultiSMPL: multi-view, multi-person SMPL-X recovery

A feed-forward network (a [VGGT](https://github.com/facebookresearch/vggt) derivative) predicts every person's SMPL-X and
a per-person silhouette mask from a few calibrated views; a mask-based **test-time optimisation (TTO)** then refines the
bodies against those masks. No 2D keypoint detector, no differentiable renderer and no ground-truth poses are used.

```
videos (V views) ─► network ──────────► Adaptive-K ───────► TTO ────────────► SMPL-X per person
                    per frame: 20        which slots are     fit the bodies     (world frame)
                    person slots         the P people,       to the masks
                    (presence, SMPL-X,   frame by frame
                    pelvis, masks)
```

The same three steps run on every dataset (the thesis pipeline, the default of every command and script):
1. **Network**: per frame and per person slot a presence probability, SMPL-X, the pelvis in 3D and a silhouette mask
   in every view.
2. **Adaptive-K** (`multismpl/inference/adaptive_k.py`, run inside the inference): causally, frame by frame, picks
   which slots are the P people and keeps who is who. When every person is clearly present it takes the most present
   slots near the previous people; otherwise every slot competes on pelvis distance, body shape, mask overlap and
   presence, and a weak copy of someone already chosen is not taken as a second person. One person (singles): the
   most present slot while it stays near the previous choice, otherwise the closest of 4 mask-ranked candidates. No
   ground truth, no cameras.
3. **TTO**: fits each chosen person's SMPL-X to its masks in all views over the whole sequence
   (`multismpl.tto.run --tracker fixed`, the people exactly as Adaptive-K chose them). In the first stage (pelvis
   only) a view is ignored for a person while its mask area suddenly halves or doubles against the running median
   (`--mask-drop 0.5`, e.g. a mask swallowed by the other person during a hug); `--mask-drop 0` turns this off.

Scores match predictions to the ground-truth people of each frame (the benchmark's protocol). The "Top-P" row is the
network alone: per frame the P most present slots with 3D NMS (0.25 m), each GT person matched to the nearest one
(`--select top2nms`, the evaluators' default for `--kind infer`). The "Adaptive-K" row scores Adaptive-K's choice
without TTO (`--select stored`).

The older pipeline (top-k slots → 4 mask candidates → Joint Candidate Tracking → TTO) is still available:
`TRACKER=jct scripts/run_benchmark.sh ...`, or `--select presence --candidates 4` for the inference and
`--tracker candidates` for `multismpl.tto.run`. Its numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## Results (MPJPE / PA-MPJPE, mm)

Checkpoint `joint4v_hard_ep8.pt`, 4 views. SMPL-24 = all 24 SMPL joints (`--joints 24`, default).

| Benchmark | Metric | Top-P | Adaptive-K | + TTO |
|---|---|---|---|---|
| MAMMA Dance (18 seq., 2 people) | SMPL-24 | 47.77 / 35.73 | 47.80 / 35.75 | **38.79 / 28.46** |
| CHI3D s03 (not trained on) | H36M-14, 500 mm gate | 46.65 / 29.48 | 46.38 / 29.47 | **34.46 / 23.57** |
| MAMMA singles (22 seq.) | SMPL-24 | 58.00 / 41.37 | 49.44 / 36.56 | **40.37 / 30.69** |
| Harmony4D test (close interaction) | SMPL-24, no gate | 43.65 / 32.93 | 43.70 / 32.86 | **35.94 / 28.04** |

Harmony4D uses one fixed set of 4 views per sequence (`configs/harmony4d_views.json`), the same for every method.
Comparisons with other methods and the older checkpoint's numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## Install

```bash
pip install -e .            # torch, numpy, scipy, opencv-python, pyyaml, smplx, Pillow
pip install -e .[dev]       # + pytest
```

Body models are not redistributable; download them yourself:
- SMPL-X (neutral / female / male) from https://smpl-x.is.tue.mpg.de
- SMPL from https://smpl.is.tue.mpg.de: `basicModel_{f,m,neutral}_lbs_10_207_0_v1.0.0.pkl` (Harmony4D ground truth is
  SMPL) and `SMPL_NEUTRAL.pkl` (its J_regressor defines the SMPL-22 metric)
- `smplx2smpl.pkl` (SMPL-X → SMPL vertex mapping) from the SMPL-X model transfer tools
- `J_regressor_h36m.npy` (H36M joint regressor, as used by SPIN / MV4DHMR)

Then copy `configs/paths.example.yaml` to `configs/paths.yaml` and fill in the checkpoint, body-model and dataset paths
(or point `MULTISMPL_PATHS` at another file).

## Run

```bash
# one benchmark end to end: inference -> network score -> TTO -> TTO score
OUT=outputs/dance DEVICE=cuda scripts/run_benchmark.sh dance        # dance | singles | chi3d | harmony4d

# or step by step
python -m multismpl.inference.mamma --out outputs/dance/infer                     # 1. network + Adaptive-K
python -m multismpl.tto.run --infer outputs/dance/infer --out outputs/dance/fit  # 2. TTO
python -m multismpl.eval.mamma --dataset dance --kind fit --pred-dir outputs/dance/fit --out outputs/dance/eval.json

# MAMMA markerless multi-person scenes (no GT; people count read from the sequence name)
OUT=outputs/markerless scripts/run_markerless.sh                                     # all sequences
OUT=outputs/markerless scripts/run_markerless.sh 260216_MultiMama_3_assist_walk_101100_1
```

For Harmony4D, run inference directly or use the same module to select and export camera views.

```bash
python -m multismpl.inference.harmony4d --out outputs/harmony4d/infer
python -m multismpl.inference.harmony4d select-views --out views.json
python -m multismpl.inference.harmony4d export --views-json views.json --out outputs/harmony4d/export
```

Inference uses `configs/harmony4d_views.json` by default (the benchmark's views); pass `--views-json views.json` to use
the same cameras as an export, or `--views-json none` for the seeded random draw of the older numbers.

Every command takes `--help`. Each step skips sequences whose output already exists, so runs can be resumed.
`TRACKER=jct scripts/run_benchmark.sh ...` runs the older Joint Candidate Tracking pipeline, `LEGACY=1` the oldest
per-dataset trackers (`multismpl.tto.run --tracker slots`); both score SMPL-22, CHI3D s04 and random Harmony4D views as
those numbers did.

### Frame-by-frame, without cameras or TTO

If the per-frame top-k selection is not good enough, and you cannot use calibrated cameras, the offline JCT or TTO
(for example on a live stream), link the candidates frame by frame instead.
This uses only the network's pelvis, presence and silhouettes.

```bash
python -m multismpl.tto.online --infer outputs/dance/infer --out outputs/dance/online   # then any eval with --kind fit
```

See [docs/ONLINE_TRACKING.md](docs/ONLINE_TRACKING.md) for the rule, why each part is there, and results.

## Train

Trains on MAMMA (synthetic) + Harmony4D in the compose format (multi-view 518×518 frames + per-person SMPL-X,
cameras and masks). Edit the "local paths" block of `configs/train/train_mamma_harmony4d.yaml` first.

```bash
pip install -e .[train]                                        # hydra-core, fvcore, tensorboard, wandb
python -m multismpl.train.launch --config train_mamma_harmony4d
torchrun --nproc_per_node 4 -m multismpl.train.launch --config train_mamma_harmony4d     # multi-GPU
```

By default the aggregator and camera head start from the pretrained VGGT-1B checkpoint and stay frozen; the temporal
SMPL head and the person-mask head are trained. Set `init_checkpoint` to a trained model to fine-tune it instead.
Logs and checkpoints go to `logs/<exp_name>/`.

## Repository layout

```
multismpl/
  paths.py            all file locations, read from configs/paths.yaml
  model/              the network: VGGT aggregator + temporal SMPL head + DPT person-mask head (+ camera head)
  body/               SMPL-X decoding and coordinate conversions
  data/               image preprocessing and the Harmony4D loader
  inference/          step 1, one module per dataset (mamma, chi3d, harmony4d); adaptive_k.py (who is who)
  tto/                step 2: silhouette losses, triangulation, tracking (fixed / JCT), the fit, CLI (run.py),
                      online.py (frame-by-frame tracking without cameras)
  eval/               step 3: one evaluator per benchmark; protocols/ holds the official protocol code
  train/              training: launch.py (entry), trainer.py, losses, utils/ (optimizer, checkpoints, logging)
configs/              model_nano4.yaml (architecture of the released checkpoint), paths.example.yaml,
                      harmony4d_views.json (benchmark views), train/train_mamma_harmony4d.yaml
scripts/              run_benchmark.sh, run_markerless.sh
tests/                CPU tests on synthetic data (pytest)
docs/                 RESULTS.md, ONLINE_TRACKING.md
```

## Tests

```bash
pytest            # CPU only, synthetic data; the end-to-end TTO test is skipped if SMPL-X is not configured
```

## Licenses

- Model code under `multismpl/model/` is derived from VGGT (Meta Platforms); see `LICENSE_VGGT.txt`. The released
  weights were initialised from the original VGGT-1B checkpoint, whose licence is **non-commercial**.
- SMPL / SMPL-X models and all datasets (MAMMA, CHI3D, Harmony4D) are under their own licences and are not
  included.
- License of this repository: TBD.
