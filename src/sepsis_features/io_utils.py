"""Typed read/write helpers for Parquet, torch tensors, and JSON.

Encodes the `.cursorrules` output-format rules in one place:
    - Tabular data → Parquet via pyarrow, compression = zstd.
    - Tensors → ``torch.save`` on CPU tensors only.
    - Metadata → JSON, 2-space indent, sorted keys.

Every writer creates parent directories if needed. Every reader raises
FileNotFoundError with a descriptive message rather than torch's less-helpful
EOFError.

Clinical note:
    ``save_tensor`` explicitly moves tensors to CPU before writing. Saving
    CUDA/MPS tensors produces device-bound files that break reload on a
    different machine — an easy footgun since the pipeline runs locally on
    MPS and the manifest check may run in a CPU-only CI container later.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch

log = logging.getLogger(__name__)

PARQUET_COMPRESSION: str = "zstd"
JSON_INDENT: int = 2


def project_root() -> Path:
    """Absolute path to the repo root (directory containing ``config.yaml``).

    Useful in scripts that need to resolve fixture paths without loading
    the full :class:`~sepsis_features.config.Config`.
    """
    return Path(__file__).resolve().parents[2]


def ensure_parent(path: Path) -> None:
    """Create the parent directory of ``path`` (including intermediates) if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file into a pandas DataFrame.

    Raises:
        FileNotFoundError: if ``path`` does not exist (with a clearer message
            than pyarrow's default).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to Parquet with zstd compression. Creates parent dirs."""
    path = Path(path)
    ensure_parent(path)
    df.to_parquet(path, compression=PARQUET_COMPRESSION, index=False)
    log.debug("wrote %s (%d rows, %d cols)", path, len(df), df.shape[1])


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV with a descriptive FileNotFoundError on missing files."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path, **kwargs)


def save_tensor(tensor: torch.Tensor, path: Path) -> None:
    """Save a tensor to disk after moving it to CPU.

    Raises:
        TypeError: if ``tensor`` is not a ``torch.Tensor`` (prevents the
            common "save an int instead of tensor" mistake).
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"save_tensor expected torch.Tensor, got {type(tensor).__name__}")
    path = Path(path)
    ensure_parent(path)
    torch.save(tensor.detach().cpu(), path)
    log.debug("wrote %s (shape=%s, dtype=%s)", path, tuple(tensor.shape), tensor.dtype)


def load_tensor(path: Path) -> torch.Tensor:
    """Load a tensor previously written by :func:`save_tensor`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tensor file not found: {path}")
    # weights_only=False is required for general tensors (default flipped in
    # recent torch versions); we trust our own saved files.
    return torch.load(path, map_location="cpu", weights_only=False)


def write_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as JSON with 2-space indent and sorted keys (per .cursorrules)."""
    path = Path(path)
    ensure_parent(path)
    with path.open("w") as fp:
        json.dump(obj, fp, indent=JSON_INDENT, sort_keys=True, default=_json_default)
        fp.write("\n")
    log.debug("wrote %s", path)


def read_json(path: Path) -> Any:
    """Read JSON. Raises FileNotFoundError with a clear message if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r") as fp:
        return json.load(fp)


def _json_default(obj: Any) -> Any:
    """JSON fallback serializer for numpy scalars, Path objects, etc.

    Keeps write_json usable with dicts that mix pandas/numpy values and
    pathlib.Path without forcing every caller to pre-convert.
    """
    if isinstance(obj, Path):
        return str(obj)
    # numpy scalars
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
