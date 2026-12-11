"""Measure the peak GPU memory of one training step of configs/train/<config>.yaml, with the aggregator frozen
(the recipe's default) and unfrozen, on a real batch of each source shape.

  CUDA_VISIBLE_DEVICES=<gpu> python scripts/measure_train_vram.py [--config train_mamma_joint] [--steps 3]
                                                                  [--clips 5] [--modes frozen,unfrozen]

What one step does is the trainer's own path: collate -> Trainer._process_batch -> bf16 autocast forward ->
MultitaskLoss -> backward -> AdamW step (lr 0, so weights do not move). Gradient checkpointing in the aggregator is on
because the model is in train mode, exactly as in training. The first step is excluded from nothing: the peak includes
the AdamW state allocation, which is what a real run hits. Reported: torch.cuda.max_memory_allocated and
max_memory_reserved per (mode, source shape, clips per batch). Data comes from the config's sources, so the
compose caches must be readable; startup indexes them (about a minute) unless --max-sequences is set.
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import default_collate

from multismpl.train.temporal import flatten_temporal_batch_for_framewise_model
from multismpl.train.trainer import Trainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='train_mamma_joint')
    ap.add_argument('--steps', type=int, default=3)
    ap.add_argument('--clips', type=str, default='', help='clips per batch, comma list (default: the config\'s '
                    'max_img_per_gpu // (views * T))')
    ap.add_argument('--modes', default='frozen,unfrozen')
    ap.add_argument('--max-sequences', type=int, default=30, help='index only this many manifests per source')
    args = ap.parse_args()
    assert torch.cuda.is_available(), 'needs a GPU'
    dev = torch.device('cuda')

    with initialize_config_dir(version_base=None, config_dir=str(REPO / 'configs/train')):
        cfg = compose(config_name=args.config, overrides=[f'debug_max_sequences={args.max_sequences}'])
    dyn = instantiate(cfg.data.train, _recursive_=False)
    concat = dyn.dataset.base_dataset
    views = int(cfg.data.train.common_config.img_nums[0])
    T = int(cfg.temporal_training.clip_length)
    default_clips = max(1, int(cfg.max_img_per_gpu) // (views * T))
    clip_counts = [int(c) for c in args.clips.split(',')] if args.clips else [default_clips]
    fake_trainer = types.SimpleNamespace(data_conf=cfg.data, normalize_cam=True, scale_by_extrinsics=cfg.scale_by_extrinsics)
    loss_fn = instantiate(cfg.loss)

    # one source per distinct native shape
    shapes = {}
    for src, ds in enumerate(concat.datasets):
        shapes.setdefault(getattr(ds, 'native_shape', None), src)

    def make_batch(src, n):
        ds = concat.datasets[src]
        offset = concat.cumulative_sizes[src - 1] if src else 0
        aspect = getattr(ds, 'native_aspect_ratio', None) or 1.0
        idx = np.random.default_rng(0).choice(len(ds), size=n, replace=False) + offset
        batch = default_collate([dyn.dataset[(int(i), views, aspect)] for i in idx])
        batch = Trainer._process_batch(fake_trainer, batch)
        return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    rows = []
    for mode in args.modes.split(','):
        model = instantiate(cfg.model, _recursive_=False).to(dev)
        model.train()
        for name, p in model.named_parameters():
            p.requires_grad_(not (mode == 'frozen' and 'aggregator' in name))
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=0.0, weight_decay=0.0)
        n_train = sum(p.numel() for p in trainable) / 1e6
        for shape, src in shapes.items():
            for n in clip_counts:
                batch = make_batch(src, n)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                try:
                    for _ in range(args.steps):
                        b = dict(batch)
                        if b['images'].dtype == torch.uint8:
                            b['images'] = b['images'].float().div_(255)
                        smpl_inputs = {k: b[k] for k in ('views_per_frame', 'temporal_num_frames', 'num_groups',
                                                         'frame_ids', 'view_ids') if k in b}
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            y_hat = model(images=b['images'], smpl_inputs=smpl_inputs)
                            loss = loss_fn(y_hat, flatten_temporal_batch_for_framewise_model(b))['objective']
                        loss.backward()
                        opt.step(); opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    status = 'ok'
                except torch.cuda.OutOfMemoryError:
                    status = 'OOM'
                    opt.zero_grad(set_to_none=True)
                row = dict(mode=mode, trainable_M=round(n_train, 1), shape=shape, clips=n, images=n * views * T,
                           status=status, peak_alloc_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                           peak_reserved_GB=round(torch.cuda.max_memory_reserved() / 2**30, 2),
                           s_per_step=round((time.time() - t0) / args.steps, 2))
                rows.append(row)
                print(row, flush=True)
                del batch
                torch.cuda.empty_cache()
        del model, opt, trainable
        torch.cuda.empty_cache()
    print('\nmode       shape        clips images  peak_alloc  peak_reserved  s/step  status')
    for r in rows:
        print(f"{r['mode']:<10} {str(r['shape']):<12} {r['clips']:>5} {r['images']:>6}  {r['peak_alloc_GB']:>8.2f}G  "
              f"{r['peak_reserved_GB']:>11.2f}G  {r['s_per_step']:>6}  {r['status']}")


if __name__ == '__main__':
    main()
