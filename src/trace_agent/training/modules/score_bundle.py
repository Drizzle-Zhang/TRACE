"""Hash-checked module banks, train OOF caches and score bundle publication."""

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from trace_agent.contracts.scores import ModuleScoreBatch
from trace_agent.contracts.task import TaskType
from trace_agent.data.module_features import DEFAULT_BATCH_SIZE, ModuleFeatures
from trace_agent.data.split_table import normalize_eids
from trace_agent.risk_skills.module_model import ModuleModel
from trace_agent.runtime.model_artifact import TraceModelArtifact, load_trace_artifact
from trace_agent.runtime.provenance import file_provenance
from trace_agent.training.manifests import write_training_manifest

_BANK_IDENTITY_FIELDS = {
    "feature_names",
    "feature_sources",
    "eids_sha256",
    "split_sha256",
    "folds_sha256",
    "fold_source",
    "settings",
    "oof_cache",
    "training",
}


def _has_bank_training_identity(manifest: Mapping[str, Any]) -> bool:
    return bool(_BANK_IDENTITY_FIELDS.intersection(manifest) or "train_target_fingerprints" in manifest)


def _check_bank_identity_fields(manifest: Mapping[str, Any]) -> None:
    missing = _BANK_IDENTITY_FIELDS.difference(manifest)
    if missing:
        raise ValueError(f"module bank training identity is incomplete: missing {sorted(missing)}")


def _check_bank_model_identity(
    manifest: Mapping[str, Any], record: Mapping[str, Any], artifact: TraceModelArtifact
) -> None:
    # Minimal compatibility envelopes have no training identity. A bank/model
    # declaring this identity must retain and agree on the complete record.
    model_has_identity = "inputs" in artifact.provenance or "settings" in artifact.training
    if not (_has_bank_training_identity(manifest) or model_has_identity):
        return
    _check_bank_identity_fields(manifest)
    inputs = artifact.provenance.get("inputs")
    source_hashes = (
        {name: value.get("sha256") for name, value in inputs.items() if isinstance(value, Mapping)}
        if isinstance(inputs, Mapping)
        else None
    )
    if source_hashes != manifest["feature_sources"]:
        raise ValueError("module bank model input fingerprint mismatch")
    for bank_field, model_field in (
        ("split_sha256", "split_table_canonical_sha256"),
        ("folds_sha256", "folds_sha256"),
        ("fold_source", "fold_source"),
    ):
        if model_field not in artifact.provenance or artifact.provenance[model_field] != manifest[bank_field]:
            raise ValueError(f"module bank model {bank_field} mismatch")
    if artifact.training.get("settings") != manifest["settings"]:
        raise ValueError("module bank model training settings mismatch")
    if artifact.training.get("train_rows_used") != record["metadata"]["eligible_train_count"]:
        raise ValueError("module bank model eligible train count mismatch")
    for field in ("validation_rows_used", "test_rows_used"):
        if artifact.training.get(field) != manifest["training"][field]:
            raise ValueError(f"module bank model {field} mismatch")
    key = (str(record["module"]), str(record["endpoint"]))
    selected = {
        (str(item["module"]), str(item["endpoint"])): tuple(item["names"])
        for item in manifest["feature_names"]
    }
    if artifact.model.feature_names != selected.get(key):
        raise ValueError("module bank model selected feature order mismatch")
    if record.get("score_scale") != artifact.model.score_scale:
        raise ValueError("module bank model score scale mismatch")


def pair_filename(module: str, endpoint: str) -> str:
    payload = json.dumps([module, endpoint], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest() + ".joblib"


def checked_file(root: Path, record: Mapping[str, Any]) -> Path:
    name = str(record["file"])
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("artifact file must be a local filename")
    path = root / name
    if file_provenance(path)["sha256"] != record["sha256"]:
        raise ValueError(f"artifact hash mismatch: {name}")
    return path


def local_record(path: Path) -> dict[str, Any]:
    provenance = file_provenance(path)
    return {"file": path.name, "sha256": provenance["sha256"], "size": provenance["size"]}


def write_oof_cache(
    path: Path,
    *,
    train_rows: np.ndarray,
    train_eids: np.ndarray,
    folds: np.ndarray,
    scores: np.ndarray,
    pred_mask: np.ndarray,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                train_rows=train_rows,
                train_eids=np.asarray(train_eids, dtype=np.str_),
                folds=folds,
                scores=scores,
                pred_mask=pred_mask,
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class ModuleBank(Mapping[tuple[str, str], ModuleModel]):
    """Index trained records without retaining deserialized estimators."""

    def __init__(self, directory: Path, manifest: dict[str, Any], task: TaskType) -> None:
        self.directory = directory
        self.manifest = manifest
        self.task = task
        self.records = {
            (str(record["module"]), str(record["endpoint"])): record
            for record in manifest["pairs"]
            if record["status"] == "trained"
        }

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self.records)

    def __contains__(self, key: object) -> bool:
        return key in self.records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key: tuple[str, str]) -> ModuleModel:
        record = self.records[key]
        manifest = self.manifest
        artifact = load_trace_artifact(
            checked_file(self.directory, record["artifact"]), component="module", task=self.task
        )
        if artifact.modules != (key[0],) or artifact.endpoints != (key[1],):
            raise ValueError("module bank pair identity mismatch")
        if not isinstance(artifact.model, ModuleModel):
            raise TypeError("module bank requires native ModuleModel")
        _check_bank_model_identity(manifest, record, artifact)
        if (
            "train_target_fingerprints" in manifest
            and artifact.provenance.get("train_target_fingerprints") != manifest["train_target_fingerprints"]
        ):
            raise ValueError("module bank model train target fingerprint mismatch")
        return artifact.model


def open_module_bank(root: str | Path, *, task: TaskType | str) -> ModuleBank:
    """Validate the index now, and validate each artifact when it is read."""
    directory = Path(root).expanduser().resolve()
    manifest_path = directory / "module_bank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or TaskType.parse(manifest["task"]) is not TaskType.parse(task):
        raise ValueError("module bank schema/task mismatch")
    if _has_bank_training_identity(manifest):
        _check_bank_identity_fields(manifest)
    seen: set[tuple[str, str]] = set()
    for record in manifest["pairs"]:
        key = (str(record["module"]), str(record["endpoint"]))
        if key in seen:
            raise ValueError("duplicate module bank pair")
        seen.add(key)
        if key[0] not in manifest["modules"] or key[1] not in manifest["endpoints"]:
            raise ValueError("unknown module bank pair reference")
        if record["status"] == "skipped":
            continue
        if record["status"] != "trained":
            raise ValueError("unknown module bank pair status")
    if "feature_names" in manifest:
        declared = {(str(item["module"]), str(item["endpoint"])) for item in manifest["feature_names"]}
        if len(declared) != len(manifest["feature_names"]) or seen != declared:
            raise ValueError("module bank configured pair coverage mismatch")
    return ModuleBank(directory, manifest, TaskType.parse(task))


def load_module_bank(
    root: str | Path, *, task: TaskType | str
) -> tuple[dict[str, Any], dict[tuple[str, str], ModuleModel]]:
    """Load and verify all models for callers that explicitly request the full bank."""
    bank = open_module_bank(root, task=task)
    return bank.manifest, dict(bank)


def load_oof_cache(root: Path, manifest: Mapping[str, Any]) -> dict[str, np.ndarray]:
    path = checked_file(root, manifest["oof_cache"])
    with np.load(path, allow_pickle=False) as archive:
        required = {"train_rows", "train_eids", "folds", "scores", "pred_mask"}
        if set(archive.files) != required:
            raise ValueError("OOF cache fields mismatch")
        cache = {key: archive[key].copy() for key in required}
    n = cache["train_rows"].size
    expected = (n, len(manifest["modules"]), len(manifest["endpoints"]))
    if any(cache[key].shape != (n,) for key in ("train_rows", "train_eids", "folds")):
        raise ValueError("OOF cache row axis mismatch")
    if cache["scores"].shape != expected or cache["pred_mask"].shape != expected:
        raise ValueError("OOF cache score axes mismatch")
    mask = cache["pred_mask"].astype(bool)
    if not np.isfinite(cache["scores"][mask]).all() or not np.isnan(cache["scores"][~mask]).all():
        raise ValueError("OOF cache score/mask mismatch")
    if "pairs" in manifest:
        trained = {
            (str(record["module"]), str(record["endpoint"]))
            for record in manifest["pairs"]
            if record["status"] == "trained"
        }
        for m, module in enumerate(manifest["modules"]):
            for d, endpoint in enumerate(manifest["endpoints"]):
                if (module, endpoint) not in trained and mask[:, m, d].any():
                    raise ValueError("OOF cache contains predictions for an untrained pair")
        for record in manifest["pairs"]:
            if record["status"] != "trained":
                continue
            count = record.get("metadata", {}).get("oof_valid_count")
            if count is None and not _has_bank_training_identity(manifest):
                continue
            m = manifest["modules"].index(record["module"])
            d = manifest["endpoints"].index(record["endpoint"])
            if count is None or count != int(mask[:, m, d].sum()):
                raise ValueError("OOF cache recorded coverage mismatch")
    return cache


def _score_pair(
    features: ModuleFeatures,
    key: tuple[str, str],
    model: ModuleModel,
    task: TaskType,
    allowed: np.ndarray,
    batch_size: int,
    scores: np.ndarray,
) -> None:
    if (model.module, model.endpoint) != key or model.task is not task:
        raise ValueError("module scoring model identity/task mismatch")
    if model.feature_names != features.feature_names[key]:
        raise ValueError("module bank selected feature order mismatch")
    for start in range(0, allowed.size, batch_size):
        rows = slice(start, start + batch_size)
        matrix = features.matrix_rows(key, rows)
        selected = allowed[rows] & np.isfinite(matrix).any(axis=1)
        if not selected.any():
            continue
        predicted = model.predict(matrix[selected])
        valid = np.isfinite(predicted)
        positions = start + np.flatnonzero(selected)[valid]
        scores[positions] = predicted[valid]


@dataclass(frozen=True)
class ScoredModules:
    """Unpublished module scores. A missing prediction is represented only by NaN."""

    participant_ids: np.ndarray
    modules: tuple[str, ...]
    endpoints: tuple[str, ...]
    scores: np.ndarray
    availability: np.ndarray
    task: TaskType


def predict_module_scores(
    features: ModuleFeatures,
    models: Mapping[tuple[str, str], ModuleModel],
    *,
    task: TaskType | str,
    batch_size: int,
    predict_rows: np.ndarray | None = None,
    scratch: Path | None = None,
) -> ScoredModules:
    modules = tuple(item.name for item in features.catalog.modules)
    endpoints = tuple(item.name for item in features.catalog.endpoints)
    n = features.participant_ids.size
    scores: np.ndarray
    if scratch is not None:
        # Each model writes contiguous rows. Reorder only the current block on publication.
        layout = (len(modules), len(endpoints), n)
        scores = np.memmap(scratch / "scores", mode="w+", dtype=np.float32, shape=layout).transpose(2, 0, 1)
        scores.fill(np.nan)
    else:
        scores = np.full((n, len(modules), len(endpoints)), np.nan, dtype=np.float32)
    allowed = np.ones(n, dtype=bool)
    if predict_rows is not None:
        allowed[:] = False
        allowed[np.asarray(predict_rows, dtype=np.int64)] = True
    module_indices = {name: i for i, name in enumerate(modules)}
    endpoint_indices = {name: i for i, name in enumerate(endpoints)}
    resolved_task = TaskType.parse(task)
    for key in models:
        if key not in features.feature_names or key not in features.matrices:
            raise ValueError("module scoring model identity/task mismatch")
        m, d = module_indices[key[0]], endpoint_indices[key[1]]
        # Scope the estimator to this call so it can be released before the next load.
        _score_pair(features, key, models[key], resolved_task, allowed, batch_size, scores[:, m, d])
    return ScoredModules(
        features.participant_ids, modules, endpoints, scores, features.availability, resolved_task
    )


def score_module_features(
    features: ModuleFeatures,
    models: Mapping[tuple[str, str], ModuleModel],
    *,
    task: TaskType | str,
    predict_rows: np.ndarray | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    scratch: Path | None = None,
) -> ModuleScoreBatch:
    """Return the full batch for training and callers that need a materialized mask."""
    values = predict_module_scores(
        features,
        models,
        task=task,
        predict_rows=predict_rows,
        batch_size=batch_size,
        scratch=scratch if features.participant_ids.size > batch_size else None,
    )
    return ModuleScoreBatch(
        participant_ids=values.participant_ids,
        modules=values.modules,
        endpoints=values.endpoints,
        scores=values.scores,
        pred_mask=np.isfinite(values.scores),
        availability=values.availability,
        task=values.task,
    )


def validate_oof_identity(
    cache: Mapping[str, np.ndarray],
    train_rows: np.ndarray,
    participant_ids: np.ndarray,
) -> None:
    if not np.array_equal(cache["train_rows"], train_rows):
        raise ValueError("OOF train row mismatch")
    if not np.array_equal(normalize_eids(cache["train_eids"]), normalize_eids(participant_ids)[train_rows]):
        raise ValueError("OOF participant mismatch")


def apply_train_oof(
    batch: ModuleScoreBatch,
    cache: Mapping[str, np.ndarray],
    train_rows: np.ndarray,
) -> ModuleScoreBatch:
    validate_oof_identity(cache, train_rows, batch.participant_ids)
    if cache["scores"].shape != (train_rows.size, len(batch.modules), len(batch.endpoints)):
        raise ValueError("OOF score axes mismatch")
    scores = batch.scores.copy()
    mask = batch.pred_mask.copy()
    scores[train_rows] = cache["scores"]
    mask[train_rows] = cache["pred_mask"]
    return ModuleScoreBatch(
        participant_ids=batch.participant_ids,
        modules=batch.modules,
        endpoints=batch.endpoints,
        scores=scores,
        pred_mask=mask,
        availability=batch.availability,
        task=batch.task,
    )


_SCORE_BLOCK_BYTES = 8 * 1024 * 1024


def _write_predictions(scores_path: Path, mask_path: Path, batch: ScoredModules | ModuleScoreBatch) -> None:
    """Validate and stream paired participant-major NPY files in one pass."""
    scores = batch.scores
    row_bytes = scores.itemsize * len(batch.modules) * len(batch.endpoints)
    rows = max(1, _SCORE_BLOCK_BYTES // max(1, row_bytes))
    with scores_path.open("wb") as output, mask_path.open("wb") as masks:
        for handle, dtype in ((output, scores.dtype), (masks, np.dtype(bool))):
            np.lib.format.write_array_header_1_0(
                handle,
                {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": scores.shape},
            )
        for start in range(0, len(scores), rows):
            selection = slice(start, start + rows)
            block = np.ascontiguousarray(scores[selection])
            if np.isinf(block).any():
                raise ValueError("module scores cannot be infinite")
            valid = np.isfinite(block)
            if isinstance(batch, ModuleScoreBatch) and not np.array_equal(valid, batch.pred_mask[selection]):
                raise ValueError("score/mask mismatch")
            if np.any(valid & ~batch.availability[selection, :, None]):
                raise ValueError("pred_mask cannot mark an unavailable module as valid")
            if block.size:
                output.write(block.data.cast("B"))
                masks.write(valid.data.cast("B"))


def write_score_bundle(
    root: str | Path,
    *,
    prefix: str,
    batch: ModuleScoreBatch | ScoredModules,
    provenance: Mapping[str, Any],
) -> Path:
    directory = Path(root).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be a non-empty filename stem")
    suffix = "oof_probs" if batch.task is TaskType.PREVALENT else "scores"
    arrays = {
        "participant_ids": np.asarray(batch.participant_ids, dtype=np.str_),
        "modules": np.asarray(batch.modules, dtype=np.str_),
        "diseases": np.asarray(batch.endpoints, dtype=np.str_),
        "avail": batch.availability,
    }
    # Do not replace a previous bundle if validation or writing fails in a later block.
    with TemporaryDirectory(dir=directory, prefix=".bundle-") as temporary:
        paths = {key: Path(temporary) / f"{prefix}_{key}.npy" for key in (*arrays, suffix, "pred_mask")}
        _write_predictions(paths[suffix], paths["pred_mask"], batch)
        for name, values in arrays.items():
            with paths[name].open("wb") as handle:
                np.save(handle, np.ascontiguousarray(values), allow_pickle=False)
        files = {name: local_record(path) for name, path in paths.items()}
        for path in paths.values():
            os.replace(path, directory / path.name)
    return write_training_manifest(
        directory / f"{prefix}_score_bundle_manifest.json",
        {
            "schema_version": 1,
            "task": batch.task.value,
            "modules": list(batch.modules),
            "endpoints": list(batch.endpoints),
            "files": files,
            "provenance": dict(provenance),
        },
    )
