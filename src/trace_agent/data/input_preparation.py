"""Materialize catalog input tables from one participant feature table."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from trace_agent.data.module_features import load_catalog, module_batch_size
from trace_agent.data.split_table import iter_eid_batches, normalize_eids


def _write_batch(path: Path, values: pd.DataFrame, *, first: bool) -> None:
    if path.suffix.lower() == ".parquet":
        values.to_parquet(path, index=False)
    else:
        separator = "," if path.suffix.lower() == ".csv" else "\t"
        values.to_csv(path, sep=separator, index=False, mode="a", header=first)


def prepare_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    settings = config.get("module_data", {})
    if not isinstance(settings, Mapping) or not settings.get("catalog_path"):
        raise ValueError("prepare-inputs requires module_data.catalog_path")
    if not settings.get("input_table_path"):
        raise ValueError("prepare-inputs requires --input-table")
    source = Path(settings["input_table_path"]).expanduser().resolve()
    id_column = str(settings.get("input_id_column", settings.get("input_eid_column", "participant_id")))
    batch_size: int | None = module_batch_size(config)
    catalog = load_catalog(settings["catalog_path"])
    table_features: dict[str, list[str]] = {table.id: [] for table in catalog.feature_tables}
    module_tables = {module.name: module.feature_table for module in catalog.modules}
    for pair in catalog.pairs:
        selected = pd.read_csv(
            pair.features_path,
            converters={pair.feature_column: lambda value: value if value.strip() else None},
            skip_blank_lines=False,
        )
        if pair.feature_column not in selected or selected[pair.feature_column].isna().any():
            raise ValueError(f"feature list missing column or names: {pair.features_path}")
        names = [str(value).strip() for value in selected[pair.feature_column]]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"feature names must be non-empty and unique: {pair.features_path}")
        required = table_features[module_tables[pair.module]]
        required.extend(name for name in names if name not in required)

    paths = [catalog.participants_path, *(table.path for table in catalog.feature_tables)]
    protected_paths = {source, catalog.path}
    protected_paths.update(pair.features_path.resolve() for pair in catalog.pairs)
    protected_paths.update(endpoint.outcome_path.resolve() for endpoint in catalog.endpoints)
    if len(set(paths)) != len(paths) or protected_paths.intersection(paths):
        raise ValueError("source, catalog, feature-list, outcome and generated table paths must be distinct")
    if any(path.suffix.lower() not in {".csv", ".tsv", ".tab", ".parquet"} for path in paths):
        raise ValueError("generated tables require .csv, .tsv, .tab, or .parquet paths")
    # Parquet destinations require a single write. Stage every table beside its
    # destination so a bad value in a later batch preserves all existing inputs.
    if any(path.suffix.lower() == ".parquet" for path in paths):
        batch_size = None
    seen: set[str] = set()
    tables: dict[str, Any] = {}
    used_columns = {id_column}
    with ExitStack() as stack:
        staged = {}
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(dir=path.parent))
            staged[path] = Path(directory) / path.name

        numeric_columns = {name for names in table_features.values() for name in names}
        for frame in iter_eid_batches(
            source, eid_column=id_column, batch_size=batch_size, numeric_columns=numeric_columns
        ):
            if id_column not in frame:
                raise ValueError(f"input table missing participant ID column {id_column!r}")
            ids = normalize_eids(frame[id_column].to_numpy(), label="input table")
            previous = len(seen)
            seen.update(ids.tolist())
            if not ids.size or len(seen) != previous + ids.size:
                raise ValueError("input table must contain unique non-empty participant IDs")
            first = previous == 0
            participants = pd.DataFrame({catalog.eid_column: ids})
            _write_batch(staged[catalog.participants_path], participants, first=first)
            for table in catalog.feature_tables:
                names = table_features[table.id]
                if first:
                    if table.eid_column in names or id_column in names:
                        raise ValueError("a selected feature name conflicts with a participant ID column")
                    present = [name for name in names if name in frame]
                    used_columns.update(present)
                    tables[table.id] = {
                        "path": str(table.path),
                        "provided_features": present,
                        "missing_features": [name for name in names if name not in frame],
                    }
                values = frame.reindex(columns=names).apply(pd.to_numeric, errors="raise")
                if np.isinf(values.to_numpy(dtype=float)).any():
                    raise ValueError(f"selected features contain infinity: {table.id}")
                values.insert(0, table.eid_column, ids)
                _write_batch(staged[table.path], values, first=first)
        for path, temporary in staged.items():
            temporary.replace(path)
    return {
        "participants": len(seen),
        "participant_table": str(catalog.participants_path),
        "feature_tables": tables,
        "unused_columns": [str(name) for name in frame if name not in used_columns],
    }
