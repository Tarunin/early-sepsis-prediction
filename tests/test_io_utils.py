"""Tests for :mod:`sepsis_features.io_utils`.

Mostly roundtrip tests — write-then-read should preserve data shape and values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sepsis_features.io_utils import (
    ensure_parent,
    load_tensor,
    project_root,
    read_csv,
    read_json,
    read_parquet,
    save_tensor,
    write_json,
    write_parquet,
)


def test_project_root_contains_config_yaml() -> None:
    assert (project_root() / "config.yaml").exists()


def test_ensure_parent_creates_missing_dirs(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c" / "file.parquet"
    assert not target.parent.exists()
    ensure_parent(target)
    assert target.parent.is_dir()


def test_parquet_roundtrip_preserves_values(tmp_path: Path) -> None:
    """Roundtrip values + int dtypes. String dtype may get promoted from
    ``object`` to pandas 3.0's pyarrow-backed StringDtype on read; that's a
    read-side promotion, not a data-loss issue — we care only that the
    values and the int dtypes survive."""
    df = pd.DataFrame(
        {
            "stay_id": pd.Series([1, 2, 3], dtype="int64"),
            "label": pd.Series([0, 1, 0], dtype="int64"),
            "obs_hours": pd.Series([3, 7, 21], dtype="int64"),
            "split": pd.Series(["train", "val", "test"], dtype="object"),
        }
    )
    path = tmp_path / "nested" / "out.parquet"
    write_parquet(df, path)
    assert path.exists()
    loaded = read_parquet(path)
    pd.testing.assert_frame_equal(loaded, df, check_dtype=False)
    for int_col in ("stay_id", "label", "obs_hours"):
        assert loaded[int_col].dtype == df[int_col].dtype


def test_read_parquet_missing_file_is_descriptive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        read_parquet(tmp_path / "ghost.parquet")


def test_read_csv_missing_file_is_descriptive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        read_csv(tmp_path / "ghost.csv")


def test_tensor_roundtrip_preserves_shape_and_dtype(tmp_path: Path) -> None:
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    path = tmp_path / "sequences.pt"
    save_tensor(tensor, path)
    loaded = load_tensor(path)
    assert loaded.shape == tensor.shape
    assert loaded.dtype == tensor.dtype
    torch.testing.assert_close(loaded, tensor)


def test_save_tensor_moves_to_cpu(tmp_path: Path) -> None:
    """save_tensor must detach and move to CPU (guard against MPS/CUDA saves)."""
    tensor = torch.randn(2, 3, requires_grad=True)
    path = tmp_path / "t.pt"
    save_tensor(tensor, path)
    loaded = load_tensor(path)
    assert loaded.device.type == "cpu"
    assert not loaded.requires_grad


def test_save_tensor_rejects_non_tensor(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        save_tensor([1, 2, 3], tmp_path / "bad.pt")  # type: ignore[arg-type]


def test_json_roundtrip_is_sorted_and_indented(tmp_path: Path) -> None:
    obj = {
        "z_field": 1,
        "a_field": "hello",
        "nested": {"y": 2, "x": 1},
    }
    path = tmp_path / "manifest.json"
    write_json(obj, path)
    text = path.read_text()
    # Keys must appear in sorted order.
    assert text.index("a_field") < text.index("z_field")
    assert text.index('"x"') < text.index('"y"')
    # 2-space indent → at least one leading pair of spaces for the first nested key.
    assert "  " in text
    # Roundtrip value equality.
    assert read_json(path) == obj


def test_json_default_serializes_numpy_scalars(tmp_path: Path) -> None:
    obj = {
        "count": np.int64(5),
        "rate": np.float32(0.109),
        "path": Path("/tmp/somewhere"),
    }
    path = tmp_path / "stats.json"
    write_json(obj, path)
    loaded = json.loads(path.read_text())
    assert loaded["count"] == 5
    assert abs(loaded["rate"] - 0.109) < 1e-6
    assert loaded["path"] == "/tmp/somewhere"
