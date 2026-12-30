from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trace_agent.contracts.scores import ModuleScoreBatch
from trace_agent.contracts.task import TaskType
from trace_agent.runtime.provenance import file_provenance


def validate_score_bundle_manifest(root: Path, *, prefix: str, task: TaskType) -> str | None:
    """Check native score files and return the declared participant identifier key."""
    path = root / f"{prefix}_score_bundle_manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    suffix = "oof_probs" if task is TaskType.PREVALENT else "scores"
    participant_key = "participant_ids" if "participant_ids" in manifest["files"] else "eids"
    expected = {participant_key, "modules", "diseases", suffix, "pred_mask", "avail"}
    if manifest.get("schema_version") != 1 or manifest.get("task") != task.value:
        raise ValueError("score bundle manifest schema/task mismatch")
    if set(manifest["files"]) != expected:
        raise ValueError("score bundle manifest file set mismatch")
    for name in expected:
        record = manifest["files"][name]
        if record["file"] != f"{prefix}_{name}.npy":
            raise ValueError("score bundle manifest filename mismatch")
        if file_provenance(root / record["file"])["sha256"] != record["sha256"]:
            raise ValueError("score bundle hash mismatch")
    return participant_key


def _load_required(path: Path, *, memory_map: bool = False) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.load(
        path,
        allow_pickle=False,
        mmap_mode="r" if memory_map else None,
    )


def _load_names(path: Path, *, allow_legacy_pickle_names: bool) -> tuple[str, ...]:
    try:
        values = _load_required(path).reshape(-1)
    except ValueError as exc:
        if "Object arrays cannot be loaded" not in str(exc):
            raise
        if not allow_legacy_pickle_names:
            raise ValueError(
                f"{path} is a legacy pickled object array; set "
                "allow_legacy_pickle_names=true only for a trusted bundle"
            ) from exc
        values = np.load(path, allow_pickle=True).reshape(-1)
        if not all(isinstance(value, (str, np.str_)) for value in values):
            raise ValueError(f"legacy name array contains non-string objects: {path}")
    return tuple(str(value) for value in values.tolist())


_SCORE_WINDOW_BYTES = 64 * 1024 * 1024


def _file_identity(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@dataclass
class ScoreWindows:
    """Access native participant-major NPY files without retaining all their mapped pages."""

    participant_ids: np.ndarray
    modules: tuple[str, ...]
    endpoints: tuple[str, ...]
    scores: np.ndarray
    pred_mask: np.ndarray
    availability: np.ndarray
    task: TaskType
    metadata: dict[str, Any]

    @property
    def n_participants(self) -> int:
        return int(self.participant_ids.size)

    def __post_init__(self) -> None:
        self.participant_ids = self.participant_ids.reshape(-1)
        self.availability = np.asarray(self.availability, dtype=bool)
        shape = (self.n_participants, len(self.modules), len(self.endpoints))
        self._identity = {}
        for name, array in (("scores", self.scores), ("pred_mask", self.pred_mask)):
            if not isinstance(array, np.memmap) or array.filename is None:
                raise ValueError("score windows require file-backed arrays")
            self._identity[array.filename] = _file_identity(os.stat(array.filename))
            if array.shape != shape:
                raise ValueError(f"{name} shape must be {shape}, got {array.shape}")
        if self.availability.shape != shape[:2]:
            raise ValueError(f"availability shape must be {shape[:2]}, got {self.availability.shape}")
        row_bytes = shape[1] * shape[2] * (self.scores.itemsize + self.pred_mask.itemsize)
        self._rows = max(1, _SCORE_WINDOW_BYTES // max(1, row_bytes))
        self._start = -1
        self._current: ModuleScoreBatch | None = None
        # Validate every row before replacing any existing prediction output.
        for start in range(0, self.n_participants, self._rows):
            self._read(start)

    def _read(self, start: int) -> ModuleScoreBatch:
        stop = min(start + self._rows, self.n_participants)

        def window(array: np.ndarray) -> np.ndarray:
            # Each window owns a short-lived mapping. Reject a new bundle at the
            # same path so a long run cannot silently mix two cohorts.
            assert isinstance(array, np.memmap) and array.filename is not None
            with open(array.filename, "rb") as handle:
                if _file_identity(os.fstat(handle.fileno())) != self._identity[array.filename]:
                    raise ValueError(f"score file changed during inference: {array.filename}")
                return np.memmap(
                    handle,
                    dtype=array.dtype,
                    mode="r",
                    offset=array.offset + start * array.strides[0],
                    shape=(stop - start, *array.shape[1:]),
                )

        return ModuleScoreBatch(
            self.participant_ids[start:stop],
            self.modules,
            self.endpoints,
            window(self.scores),
            window(self.pred_mask),
            self.availability[start:stop],
            self.task,
            self.metadata,
        )

    def row(self, index: int) -> tuple[ModuleScoreBatch, int]:
        start = index // self._rows * self._rows
        if self._current is None or self._start != start:
            self._current = self._read(start)
            self._start = start
        return self._current, index - start


def load_module_score_bundle(
    input_dir: str | Path,
    *,
    prefix: str,
    task: TaskType | str,
    allow_legacy_pickle_names: bool = False,
) -> ModuleScoreBatch:
    batch = open_score_bundle(
        input_dir,
        prefix=prefix,
        task=task,
        allow_legacy_pickle_names=allow_legacy_pickle_names,
        windowed=False,
    )
    assert isinstance(batch, ModuleScoreBatch)
    return batch


def open_score_bundle(
    input_dir: str | Path,
    *,
    prefix: str,
    task: TaskType | str,
    allow_legacy_pickle_names: bool,
    windowed: bool,
) -> ModuleScoreBatch | ScoreWindows:
    root = Path(input_dir).expanduser().resolve()
    resolved_task = TaskType.parse(task)
    participant_key = validate_score_bundle_manifest(root, prefix=prefix, task=resolved_task)
    if participant_key is None:
        participant_key = "participant_ids"
        if not (root / f"{prefix}_participant_ids.npy").is_file() and (root / f"{prefix}_eids.npy").is_file():
            participant_key = "eids"
    score_suffix = "oof_probs" if resolved_task is TaskType.PREVALENT else "scores"
    scores = _load_required(root / f"{prefix}_{score_suffix}.npy", memory_map=True)
    mask = _load_required(root / f"{prefix}_pred_mask.npy", memory_map=True)
    # Legacy Fortran-order bundles cannot be sliced by participant byte offset.
    use_windows = (
        windowed
        and scores.flags.c_contiguous
        and mask.flags.c_contiguous
        and scores.nbytes + mask.nbytes > _SCORE_WINDOW_BYTES
    )
    constructor = ScoreWindows if use_windows else ModuleScoreBatch
    return constructor(
        participant_ids=_load_required(root / f"{prefix}_{participant_key}.npy", memory_map=True),
        modules=_load_names(
            root / f"{prefix}_modules.npy",
            allow_legacy_pickle_names=allow_legacy_pickle_names,
        ),
        endpoints=_load_names(
            root / f"{prefix}_diseases.npy",
            allow_legacy_pickle_names=allow_legacy_pickle_names,
        ),
        scores=scores,
        pred_mask=mask,
        availability=_load_required(root / f"{prefix}_avail.npy", memory_map=True),
        task=resolved_task,
        metadata={
            "input_dir": str(root),
            "prefix": prefix,
            "participant_ids_file": f"{prefix}_{participant_key}.npy",
            "memory_mapped": True,
        },
    )


def select_participant(batch: ModuleScoreBatch | ScoreWindows, index: int) -> ModuleScoreBatch:
    """Return one participant while preserving all named axes."""

    resolved = int(index)
    if resolved < 0:
        resolved += batch.n_participants
    if resolved < 0 or resolved >= batch.n_participants:
        raise IndexError(index)
    source_index = resolved
    if isinstance(batch, ScoreWindows):
        batch, resolved = batch.row(resolved)
    return ModuleScoreBatch(
        participant_ids=batch.participant_ids[resolved : resolved + 1],
        modules=batch.modules,
        endpoints=batch.endpoints,
        scores=batch.scores[resolved : resolved + 1],
        pred_mask=batch.pred_mask[resolved : resolved + 1],
        availability=batch.availability[resolved : resolved + 1],
        task=batch.task,
        metadata={
            **batch.metadata,
            "source_participant_index": source_index,
        },
    )


def select_participants(
    batch: ModuleScoreBatch,
    indices: np.ndarray,
) -> ModuleScoreBatch:
    """Select participant rows while preserving all named axes."""

    rows = np.asarray(indices, dtype=np.int64).reshape(-1)
    if rows.size and (int(np.min(rows)) < 0 or int(np.max(rows)) >= batch.n_participants):
        raise IndexError("participant indices are outside the score bundle")
    return ModuleScoreBatch(
        participant_ids=batch.participant_ids[rows],
        modules=batch.modules,
        endpoints=batch.endpoints,
        scores=batch.scores[rows],
        pred_mask=batch.pred_mask[rows],
        availability=batch.availability[rows],
        task=batch.task,
        metadata={
            **batch.metadata,
            "source_participant_indices": rows.copy(),
        },
    )
