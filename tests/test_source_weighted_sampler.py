"""SourceWeightedBatchSampler: single-source batches at each source's native aspect ratio, configured shares,
auto (null) shares by size, and identical source per step on every DDP rank."""
import numpy as np
import pytest
from torch.utils.data import ConcatDataset, Dataset

from multismpl.data.dynamic_dataloader import SourceWeightedBatchSampler


class _Src(Dataset):
    def __init__(self, n, aspect):
        self.n, self.native_aspect_ratio = n, aspect

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def _make(weights, sizes=(1600, 700, 6000), aspects=(1.0, 0.73, 1.0), **kw):
    concat = ConcatDataset([_Src(n, a) for n, a in zip(sizes, aspects)])
    return concat, SourceWeightedBatchSampler(concat, weights, image_num_range=[8, 8], aspect_ratio_range=[1.0, 1.0],
                                              max_img_per_gpu=120, temporal_multiplier=3, **kw)


def _source(concat, idx):
    return int(np.searchsorted(concat.cumulative_sizes, idx, side='right'))


def test_single_source_batches_and_shares():
    concat, s = _make([None, None, 0.15])
    assert s.batch_size == 5
    counts = np.zeros(3)
    for batch in s:
        srcs = {_source(concat, i) for i, _, _ in batch}
        assert len(srcs) == 1
        src = srcs.pop()
        assert {a for _, _, a in batch} == {concat.datasets[src].native_aspect_ratio}
        assert {v for _, v, _ in batch} == {8}
        counts[src] += 1
    share = counts / counts.sum()
    assert abs(share[2] - 0.15) < 0.01
    # auto sources split the remaining 85% by size (1600 : 700)
    assert abs(share[0] / share[1] - 1600 / 700) < 0.05
    # default epoch: the auto sources see their clips about once
    assert abs(counts[0] * 5 - 1600) <= 5 and abs(counts[1] * 5 - 700) <= 5


def test_ranks_draw_same_source_disjoint_clips():
    seen = []
    for rank in range(2):
        concat, s = _make([0.6, 0.25, 0.15], num_replicas=2, rank=rank, steps_per_epoch=50)
        s.set_epoch(3)
        seen.append(list(s))
    assert len(seen[0]) == len(seen[1]) == 50
    for b0, b1 in zip(*seen):
        assert _source(concat, b0[0][0]) == _source(concat, b1[0][0])
        assert not ({i for i, _, _ in b0} & {i for i, _, _ in b1})


def test_rejects_range_of_views_and_overfull_fixed_weights():
    concat = ConcatDataset([_Src(100, 1.0)])
    with pytest.raises(ValueError):
        SourceWeightedBatchSampler(concat, [1.0], image_num_range=[4, 8], aspect_ratio_range=[1.0, 1.0])
    concat = ConcatDataset([_Src(100, 1.0), _Src(100, 1.0)])
    with pytest.raises(ValueError):
        SourceWeightedBatchSampler(concat, [None, 1.0], image_num_range=[8, 8], aspect_ratio_range=[1.0, 1.0])
