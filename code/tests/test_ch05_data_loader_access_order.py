import pytest
import torch

from ch05.gpudirect_storage_example import OptimizedDataLoader, OptimizedDataset


def test_access_order_reuses_data_and_returns_every_requested_row():
    sequential = OptimizedDataset(size=17, feature_dim=8)
    random = OptimizedDataset(use_sequential_access=False, source=sequential)
    assert random.data is sequential.data
    assert random.labels is sequential.labels
    assert random.indices != sequential.indices
    assert sorted(random.indices) == sequential.indices

    for dataset in (sequential, random):
        loader = OptimizedDataLoader(dataset, batch_size=8, num_workers=0, pin_memory=False)
        metrics = loader.benchmark_throughput(num_batches=3)
        assert metrics["total_samples"] == 17
        assert metrics["samples_per_second"] == 17 / metrics["elapsed_time"]


def test_access_order_rejects_a_corrupted_label_in_the_last_batch():
    dataset = OptimizedDataset(size=17, feature_dim=8)
    loader = OptimizedDataLoader(dataset, batch_size=8, num_workers=0, pin_memory=False)
    batches = list(loader.loader)
    batches[-1][1][-1] = torch.iinfo(torch.int64).max
    loader.loader = batches

    with pytest.raises(AssertionError):
        loader.benchmark_throughput(num_batches=3)
