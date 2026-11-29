#!/usr/bin/env python3
"""Load sequence CSV splits into disk-backed NumPy arrays for RNN training."""

import csv
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import numpy as np


SplitName = Literal["train", "val", "test"]
TARGET_NAMES = ("arrivees_suivante", "departs_suivante")
_COLUMN_PATTERN = re.compile(r"(.+)_t-(\d+)")
_MISSING = object()


@dataclass(frozen=True)
class SplitData:
    """Disk-backed features and targets, with the sequence schema."""

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    window: int
    # Target-hour variables (one vector per sample); shape (samples, 0) for older splits.
    C: np.ndarray | None = None
    context_names: tuple[str, ...] = ()


def _split_header(columns: list[str]) -> tuple[list[str], tuple[str, ...]]:
    """Separate `<feature>_t-<lag>` sequence columns from the trailing target-hour columns."""
    sequence_width = 0
    while sequence_width < len(columns) and _COLUMN_PATTERN.fullmatch(columns[sequence_width]):
        sequence_width += 1
    context = tuple(columns[sequence_width:])
    if any(_COLUMN_PATTERN.fullmatch(column) for column in context):
        raise ValueError("Sequence columns must come before target-hour columns.")
    if len(set(context)) != len(context):
        raise ValueError("Target-hour column names are duplicated.")
    return columns[:sequence_width], context


def _validate_feature_header(columns: list[str]) -> tuple[tuple[str, ...], int]:
    parsed = []
    for column in columns:
        match = _COLUMN_PATTERN.fullmatch(column)
        if match is None:
            raise ValueError(f"Invalid sequence feature column: {column!r}.")
        parsed.append((match.group(1), int(match.group(2))))

    if not parsed:
        raise ValueError("The X split has no feature columns.")

    groups: list[tuple[int, list[str]]] = []
    for feature, lag in parsed:
        if not groups or groups[-1][0] != lag:
            groups.append((lag, []))
        groups[-1][1].append(feature)

    feature_names = tuple(groups[0][1])
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names are duplicated within a time step.")
    lags = [lag for lag, _ in groups]
    expected_lags = list(range(len(groups) - 1, -1, -1))
    if lags != expected_lags:
        raise ValueError("Feature lags must be ordered from oldest to newest (t-window+1 to t-0).")
    if any(tuple(names) != feature_names for _, names in groups[1:]):
        raise ValueError("Each time step must have the same features in the same order.")
    return feature_names, len(groups)


def _read_headers(
    x_path: Path, y_path: Path
) -> tuple[list[str], list[str], tuple[str, ...], int, tuple[str, ...]]:
    with x_path.open("r", encoding="utf-8-sig", newline="") as x_file:
        x_header = next(csv.reader(x_file), None)
    with y_path.open("r", encoding="utf-8-sig", newline="") as y_file:
        y_header = next(csv.reader(y_file), None)

    if not x_header or x_header[0] != "sample_id":
        raise ValueError(f"Invalid X header in {x_path}.")
    if not y_header or y_header[0] != "sample_id":
        raise ValueError(f"Invalid y header in {y_path}.")
    if tuple(y_header[1:]) != TARGET_NAMES:
        raise ValueError(f"Expected target columns {TARGET_NAMES}; found {tuple(y_header[1:])}.")
    sequence_columns, context_names = _split_header(x_header[1:])
    feature_names, window = _validate_feature_header(sequence_columns)
    return x_header, y_header, feature_names, window, context_names


def _aligned_rows(
    x_path: Path,
    y_path: Path,
    expected_x_header: list[str],
    expected_y_header: list[str],
):
    with x_path.open("r", encoding="utf-8-sig", newline="") as x_file, y_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as y_file:
        x_reader, y_reader = csv.reader(x_file), csv.reader(y_file)
        if next(x_reader, None) != expected_x_header or next(y_reader, None) != expected_y_header:
            raise ValueError("A split CSV header changed while it was being loaded.")
        for row_number, pair in enumerate(zip_longest(x_reader, y_reader, fillvalue=_MISSING), start=2):
            x_row, y_row = pair
            if x_row is _MISSING or y_row is _MISSING:
                raise ValueError(f"X and y row counts differ at CSV row {row_number}.")
            if len(x_row) != len(expected_x_header) or len(y_row) != len(expected_y_header):
                raise ValueError(f"Invalid column count at CSV row {row_number}.")
            if not x_row[0] or x_row[0] != y_row[0]:
                raise ValueError(f"X/y sample_id mismatch at CSV row {row_number}.")
            yield x_row, y_row


def _source_fingerprint(*paths: Path) -> str:
    """Return a content-based key for the source CSV files."""
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _load_cached_split(
    x_path: Path,
    y_path: Path,
    c_path: Path,
    feature_names: tuple[str, ...],
    window: int,
    context_names: tuple[str, ...],
):
    """Load a matching cache when all arrays have the expected schema."""
    if not x_path.exists() or not y_path.exists() or not c_path.exists():
        return None

    x_map = np.load(x_path, mmap_mode="r")
    y_map = np.load(y_path, mmap_mode="r")
    c_map = np.load(c_path, mmap_mode="r")
    if (
        x_map.dtype != np.float32
        or y_map.dtype != np.float32
        or x_map.ndim != 3
        or x_map.shape[0] == 0
        or x_map.shape[1:] != (window, len(feature_names))
        or y_map.shape != (x_map.shape[0], len(TARGET_NAMES))
        or c_map.dtype != np.float32
        or c_map.shape != (x_map.shape[0], len(context_names))
    ):
        raise ValueError(f"Invalid cached arrays for {x_path.stem}.")
    return SplitData(
        X=x_map,
        y=y_map,
        feature_names=feature_names,
        target_names=TARGET_NAMES,
        window=window,
        C=c_map,
        context_names=context_names,
    )


def load_split(
    split_dir: str | Path,
    split: SplitName,
    cache_dir: str | Path | None = None,
) -> SplitData:
    """Convert one X/y CSV split to float32 .npy memmaps and return read-only maps.

    A content-based cache key reuses arrays when both CSVs are unchanged. On a
    cache miss, the CSVs are scanned to validate row alignment and count samples,
    then streamed to disk-backed arrays. By default, cache files go into
    ``<split_dir>/.rnn-cache``.

    ``X`` holds the ``<feature>_t-<lag>`` columns, shape (samples, window,
    features). ``C`` holds the target-hour columns that follow them, shape
    (samples, context features); it has zero columns for older splits.
    """
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val', or 'test'.")

    split_dir = Path(split_dir)
    x_path, y_path = split_dir / f"X_{split}.csv", split_dir / f"y_{split}.csv"
    x_header, y_header, feature_names, window, context_names = _read_headers(x_path, y_path)
    sequence_width = window * len(feature_names)
    cache_dir = Path(cache_dir) if cache_dir is not None else split_dir / ".rnn-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _source_fingerprint(x_path, y_path)
    x_path_out = cache_dir / f"X_{split}_{fingerprint}.npy"
    y_path_out = cache_dir / f"y_{split}_{fingerprint}.npy"
    c_path_out = cache_dir / f"C_{split}_{fingerprint}.npy"
    cached = _load_cached_split(x_path_out, y_path_out, c_path_out, feature_names, window, context_names)
    if cached is not None:
        return cached

    sample_count = sum(1 for _ in _aligned_rows(x_path, y_path, x_header, y_header))
    if sample_count == 0:
        raise ValueError(f"The {split} split has no samples.")

    temporary_paths: list[Path] = []
    x_map = y_map = None
    try:
        for output_path in (x_path_out, y_path_out, c_path_out):
            with tempfile.NamedTemporaryFile(
                prefix=f".{output_path.stem}.", suffix=".tmp.npy", dir=cache_dir, delete=False
            ) as temporary_file:
                temporary_paths.append(Path(temporary_file.name))

        x_map = np.lib.format.open_memmap(
            temporary_paths[0], mode="w+", dtype=np.float32,
            shape=(sample_count, window, len(feature_names)),
        )
        y_map = np.lib.format.open_memmap(
            temporary_paths[1], mode="w+", dtype=np.float32,
            shape=(sample_count, len(TARGET_NAMES)),
        )
        # The target-hour context is small: keep it in RAM and save it at the end.
        c_values = np.empty((sample_count, len(context_names)), dtype=np.float32)
        row_count = 0
        for row_count, (x_row, y_row) in enumerate(
            _aligned_rows(x_path, y_path, x_header, y_header), start=1
        ):
            if row_count > sample_count:
                raise ValueError("The split gained rows while it was being loaded.")
            try:
                values = np.asarray(x_row[1:], dtype=np.float32)
                y_values = np.asarray(y_row[1:], dtype=np.float32)
            except ValueError as error:
                raise ValueError(f"Invalid numeric value at CSV row {row_count + 1}.") from error
            if not np.isfinite(values).all() or not np.isfinite(y_values).all():
                raise ValueError(f"Non-finite numeric value at CSV row {row_count + 1}.")
            x_map[row_count - 1] = values[:sequence_width].reshape(window, len(feature_names))
            c_values[row_count - 1] = values[sequence_width:]
            y_map[row_count - 1] = y_values
        if row_count != sample_count:
            raise ValueError("The split lost rows while it was being loaded.")

        x_map.flush()
        y_map.flush()
        del x_map, y_map
        x_map = y_map = None
        os.replace(temporary_paths[0], x_path_out)
        os.replace(temporary_paths[1], y_path_out)
        with temporary_paths[2].open("wb") as context_file:
            np.save(context_file, c_values)
        os.replace(temporary_paths[2], c_path_out)
    finally:
        if x_map is not None:
            del x_map
        if y_map is not None:
            del y_map
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    return SplitData(
        X=np.load(x_path_out, mmap_mode="r"),
        y=np.load(y_path_out, mmap_mode="r"),
        feature_names=feature_names,
        target_names=TARGET_NAMES,
        window=window,
        C=np.load(c_path_out, mmap_mode="r"),
        context_names=context_names,
    )
