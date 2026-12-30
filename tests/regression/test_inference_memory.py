"""Bound temporary allocations when reading cohort-sized inference inputs."""

import tracemalloc

import numpy as np
import pytest

from tests.regression.test_planning_contracts import _runtime_fixture
from trace_agent.contracts.scores import ModuleScoreBatch
from trace_agent.contracts.task import TaskType
from trace_agent.data.arrays import select_participant
from trace_agent.runtime.artifacts import build_trace_agent


def test_score_validation_bounds_temporaries_and_checks_last_block():
    scores = np.ones((257, 16, 1024), dtype=np.float32)
    mask = np.ones_like(scores, dtype=bool)
    available = np.ones(scores.shape[:2], dtype=bool)

    def load():
        return ModuleScoreBatch(
            participant_ids=np.arange(len(scores)),
            modules=tuple(map(str, range(16))),
            endpoints=tuple(map(str, range(1024))),
            scores=scores,
            pred_mask=mask,
            availability=available,
            task=TaskType.LONGITUDINAL,
        )

    tracemalloc.start()
    try:
        load()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < mask.nbytes
    available[-1, -1] = False
    with pytest.raises(ValueError, match="unavailable module"):
        load()
    available[-1, -1] = True
    mask[-1, -1, -1] = False
    with pytest.raises(ValueError, match="masked-out scores must be NaN"):
        load()
    mask[-1, -1, -1] = True
    scores[-1, -1, -1] = np.inf
    with pytest.raises(ValueError, match="valid module scores must be finite"):
        load()


@pytest.mark.parametrize("suffix", ["npy", "npz"])
def test_contributions_use_the_source_participant_and_map_npy(tmp_path, suffix):
    _, config = _runtime_fixture(tmp_path, task=TaskType.PREVALENT)
    scores = np.ones((1024, 1, 1), dtype=np.float32)
    batch = ModuleScoreBatch(
        np.arange(len(scores)), ("M1",), ("D1",), scores, scores > 0, scores[:, :, 0] > 0, TaskType.PREVALENT
    )
    path = tmp_path / f"contributions.{suffix}"
    values = np.zeros((len(scores), 1, 2048), dtype=np.float64)
    values[0, 0, 0], values[-1, 0, 0] = -1, 1
    if suffix == "npy":
        np.save(path, values)
    else:
        np.savez_compressed(path, contributions=values)
    np.save(tmp_path / "weights.npy", np.ones((1, 2048), dtype=np.float32))
    config["consistency"] = {
        "enabled": True,
        "contributions": path,
        "feature_weights": tmp_path / "weights.npy",
    }
    tracemalloc.start()
    try:
        agent = build_trace_agent(config, batch=batch)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if suffix == "npy":
        assert peak < values.size * np.dtype(np.float32).itemsize
    result = agent.assess(select_participant(batch, -1), initial_used_modules=np.array([True]))
    assert result.consistency.feature_scores[0, 0] == pytest.approx(1 / (1 + np.exp(-1)))


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_inference_validates_and_reads_score_windows_in_global_order(tmp_path, monkeypatch, task):
    from trace_agent.cli import operations
    from trace_agent.data import arrays
    from trace_agent.training.modules.score_bundle import write_score_bundle

    scores = np.arange(42, dtype=np.float32).reshape(7, 2, 3) / 42
    scores[2, 0] = np.nan
    batch = ModuleScoreBatch(
        np.array([f"sample_{i}" for i in range(7)]),
        ("m1", "m2"),
        ("e1", "e2", "e3"),
        scores,
        np.isfinite(scores),
        np.isfinite(scores).any(axis=2),
        task,
    )
    manifest = write_score_bundle(tmp_path, prefix="demo", batch=batch, provenance={})
    config = {"task": task, "data": {"input_dir": tmp_path, "prefix": "demo"}}
    monkeypatch.setattr(arrays, "_SCORE_WINDOW_BYTES", 60, raising=False)
    seen = []
    initialize = ModuleScoreBatch.__post_init__

    def count_rows(self):
        seen.append(self.n_participants)
        initialize(self)

    monkeypatch.setattr(ModuleScoreBatch, "__post_init__", count_rows)
    loaded = operations._load_batch(config, windowed=True)
    assert seen and max(seen) <= 2 and sum(seen) == 7
    assert loaded.n_participants == 7
    for i in (0, 1, 2, 4, 5, -1, 1):
        row = select_participant(loaded, i)
        assert row.metadata["source_participant_index"] == i % 7
        for field in ("participant_ids", "scores", "pred_mask", "availability"):
            np.testing.assert_array_equal(getattr(row, field)[0], getattr(batch, field)[i])
    manifest.unlink()
    invalid = batch.pred_mask.copy()
    invalid[-1, 1, 2] = False
    np.save(tmp_path / "demo_pred_mask.npy", invalid)
    with pytest.raises(ValueError, match="masked-out"):
        operations._load_batch(config, windowed=True)


def test_windowed_inference_preserves_shape_checks(tmp_path, monkeypatch):
    from trace_agent.cli import operations
    from trace_agent.data import arrays

    monkeypatch.setattr(arrays, "_SCORE_WINDOW_BYTES", 8, raising=False)
    for prefix, values in {
        "participant_ids": np.arange(8),
        "modules": ["M1"],
        "diseases": ["D1"],
        "avail": np.ones((8, 1), bool),
        "oof_probs": np.ones((9, 1, 1), np.float32),
        "pred_mask": np.ones((8, 1, 1), bool),
    }.items():
        np.save(tmp_path / f"demo_{prefix}.npy", values)
    with pytest.raises(ValueError, match="scores shape"):
        operations._load_batch({"data": {"input_dir": tmp_path, "prefix": "demo"}}, windowed=True)


def test_windowed_reader_rejects_replaced_score_file(tmp_path, monkeypatch):
    from trace_agent.cli import operations
    from trace_agent.data import arrays
    from trace_agent.training.modules.score_bundle import write_score_bundle

    scores = np.ones((10, 1, 1), np.float32)
    batch = ModuleScoreBatch(
        np.arange(10), ("M",), ("D",), scores, scores > 0, scores[:, :, 0] > 0, TaskType.PREVALENT
    )
    write_score_bundle(tmp_path, prefix="demo", batch=batch, provenance={})
    monkeypatch.setattr(arrays, "_SCORE_WINDOW_BYTES", 10)
    loaded = operations._load_batch({"data": {"input_dir": tmp_path, "prefix": "demo"}}, windowed=True)
    assert select_participant(loaded, 0).scores.item() == 1
    np.save(tmp_path / "next.npy", np.zeros_like(scores))
    (tmp_path / "next.npy").replace(tmp_path / "demo_oof_probs.npy")
    with pytest.raises(ValueError, match="changed"):
        select_participant(loaded, 9)
