from __future__ import annotations

from pathlib import Path

import pytest

from labs.train_distributed.training_utils import utils


def test_mrpc_hub_source_is_canonical_and_pinned() -> None:
    assert utils.MRPC_DATASET_ID == "nyu-mll/glue"
    assert utils.MRPC_DATASET_CONFIG == "mrpc"
    assert utils.MRPC_DATASET_REVISION == "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    assert utils._MRPC_LOCAL_FILES == {
        "train": (
            "train-00000-of-00001.parquet",
            "61fd41301e0e244b0420c4350a170c8e7cf64740335fc875a4af2d79af0df0af",
        ),
        "validation": (
            "validation-00000-of-00001.parquet",
            "33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f",
        ),
        "test": (
            "test-00000-of-00001.parquet",
            "a623ed1cbdf445b11f8e249acbf649d7d3a5ee58c918554c40cbd8307e488693",
        ),
    }


def test_local_mrpc_source_rejects_content_outside_the_pinned_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(utils.MRPC_LOCAL_DATA_DIR_ENV, str(tmp_path))
    for filename, _sha256 in utils._MRPC_LOCAL_FILES.values():
        (tmp_path / filename).write_bytes(b"parquet-placeholder")

    with pytest.raises(RuntimeError, match="Pinned MRPC train checksum differs"):
        utils._local_mrpc_data_files()


def test_local_mrpc_source_rejects_a_missing_pinned_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(utils.MRPC_LOCAL_DATA_DIR_ENV, str(tmp_path))
    with pytest.raises(RuntimeError, match="Pinned MRPC train data"):
        utils._local_mrpc_data_files()
