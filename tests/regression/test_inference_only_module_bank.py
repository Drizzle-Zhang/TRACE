"""Inference exports require feature identity without invented training records."""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from tests.module_fixtures import module_config, write_module_inputs
from trace_agent.data.arrays import load_module_score_bundle
from trace_agent.data.module_features import load_catalog, load_module_features
from trace_agent.risk_skills.module_model import ModuleModel
from trace_agent.runtime.model_artifact import TraceModelArtifact, dump_trace_artifact, load_trace_artifact
from trace_agent.training.modules.score_bundle import local_record, pair_filename, score_module_features
from trace_agent.training.modules.service import score_modules


class InferenceEstimator:
    classes_ = np.array([0, 1])

    def predict_proba(self, matrix):
        positive = 1.0 / (1.0 + np.exp(-matrix[:, 0]))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, matrix, *, output_margin):
        assert output_margin
        return matrix[:, 0]


def _write_inference_bank(root, *, task="prevalent"):
    write_module_inputs(root, task=task)
    config = module_config(root, task=task)
    config["module_data"]["score_mode"] = "inference"
    features = load_module_features(load_catalog(root / "catalog.yaml"))
    bank = root / "bank"
    records = []
    models = {}
    for key, names in features.feature_names.items():
        model = ModuleModel(task, *key, names, InferenceEstimator())
        path = dump_trace_artifact(
            TraceModelArtifact("module", task, model, (key[0],), (key[1],)),
            bank / pair_filename(*key),
        )
        records.append(
            {
                "module": key[0],
                "endpoint": key[1],
                "status": "trained",
                "selected_features": list(names),
                "score_scale": model.score_scale,
                "artifact": local_record(path),
            }
        )
        models[key] = model
    manifest = {
        "schema_version": 1,
        "task": task,
        "modules": [item.name for item in features.catalog.modules],
        "endpoints": [item.name for item in features.catalog.endpoints],
        "inference_only": True,
        "participant_inputs_included": False,
        "pairs": records,
    }
    path = bank / "module_bank_manifest.json"
    path.write_text(json.dumps(manifest))
    (root / "outcome.csv").unlink()
    (root / "splits.csv").unlink()
    return config, path, manifest, features, models


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_minimal_inference_bank_scores_without_training_identity(tmp_path, task):
    config, _, _, features, models = _write_inference_bank(tmp_path, task=task)
    expected = score_module_features(features, models, task=task)

    score_modules(config)

    actual = load_module_score_bundle(tmp_path / "prepared", prefix="cohort", task=task)
    np.testing.assert_array_equal(actual.scores, expected.scores)
    np.testing.assert_array_equal(actual.pred_mask, expected.pred_mask)
    np.testing.assert_array_equal(actual.availability, expected.availability)


@pytest.mark.parametrize("change", ["record_order", "model_order", "missing_pair"])
def test_minimal_inference_bank_rejects_mismatched_feature_or_pair_identity(tmp_path, change):
    config, path, manifest, _, _ = _write_inference_bank(tmp_path)
    record = manifest["pairs"][0]
    if change == "record_order":
        record["selected_features"].reverse()
    elif change == "model_order":
        artifact_path = path.parent / record["artifact"]["file"]
        artifact = load_trace_artifact(artifact_path, component="module", task="prevalent")
        altered = replace(artifact.model, feature_names=tuple(reversed(artifact.model.feature_names)))
        dump_trace_artifact(replace(artifact, model=altered), artifact_path)
        record["artifact"] = local_record(artifact_path)
    else:
        manifest["pairs"].pop()
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="module bank.*(feature|pair).*mismatch"):
        score_modules(config)
    assert not (tmp_path / "prepared/cohort_scores.npy").exists()


def test_minimal_inference_bank_allows_skipped_pair_without_selected_features(tmp_path):
    config, path, manifest, _, _ = _write_inference_bank(tmp_path)
    manifest["pairs"][1] = {
        "module": "M2",
        "endpoint": "D1",
        "status": "skipped",
        "reason": "no original fitted model",
    }
    path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.yaml"
    catalog = yaml.safe_load(catalog_path.read_text())
    catalog["pairs"].pop()
    catalog_path.write_text(yaml.safe_dump(catalog, sort_keys=False))

    score_modules(config)

    batch = load_module_score_bundle(tmp_path / "prepared", prefix="cohort", task="prevalent")
    assert batch.pred_mask[:, 0, 0].all()
    assert not batch.pred_mask[:, 1, 0].any()
    assert np.isnan(batch.scores[:, 1, 0]).all()


def test_minimal_inference_bank_requires_every_trained_pair_in_catalog(tmp_path):
    config, _, _, _, _ = _write_inference_bank(tmp_path)
    catalog_path = tmp_path / "catalog.yaml"
    catalog = yaml.safe_load(catalog_path.read_text())
    catalog["pairs"].pop()
    catalog_path.write_text(yaml.safe_dump(catalog, sort_keys=False))

    with pytest.raises(ValueError, match="module bank.*pair.*mismatch"):
        score_modules(config)


@pytest.mark.parametrize("bad_size", [0, -1, True, 1.5, "2", None])
def test_invalid_module_batch_size_is_rejected(tmp_path, bad_size):
    config, *_ = _write_inference_bank(tmp_path)
    config["module_data"]["batch_size"] = bad_size
    with pytest.raises(ValueError, match=r"module_data\.batch_size"):
        score_modules(config)


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_score_modules_streams_each_model_once_and_bounds_predictions(tmp_path, monkeypatch, task):
    import weakref

    from trace_agent.training.modules import score_bundle

    config, _, _, features, models = _write_inference_bank(tmp_path, task=task)
    expected = score_module_features(features, models, task=task)
    config["module_data"]["batch_size"] = 37
    loaded = []
    calls = []
    predict = ModuleModel.predict

    def load(*args, **kwargs):
        assert all(ref() is None for ref in loaded), "previous estimator is still resident"
        artifact = load_trace_artifact(*args, **kwargs)
        loaded.append(weakref.ref(artifact.model))
        return artifact

    def track(model, matrix):
        calls.append(len(matrix))
        return predict(model, matrix)

    monkeypatch.setattr(score_bundle, "load_trace_artifact", load)
    monkeypatch.setattr(ModuleModel, "predict", track)
    score_modules(config)
    assert len(loaded) == len(models)
    assert max(calls) <= 37 and sum(calls) == expected.pred_mask.sum()
    actual = load_module_score_bundle(tmp_path / "prepared", prefix="cohort", task=task)
    for field in ("participant_ids", "scores", "pred_mask", "availability"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def test_corrupt_last_model_preserves_prior_scores_even_for_missing_inputs(tmp_path):
    config, path, manifest, *_ = _write_inference_bank(tmp_path)
    config["module_data"]["batch_size"] = 32
    score_modules(config)
    previous = {p.name: p.read_bytes() for p in (tmp_path / "prepared").iterdir()}
    table = tmp_path / "features.csv"
    rows = table.read_text().splitlines()
    table.write_text(rows[0] + "\n" + "".join(row.rsplit(",", 1)[0] + ",\n" for row in rows[1:]))
    (path.parent / manifest["pairs"][-1]["artifact"]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        score_modules(config)
    assert previous == {p.name: p.read_bytes() for p in (tmp_path / "prepared").iterdir()}


def test_scoring_in_batches_preserves_missing_values_and_file_order(tmp_path):
    config, _, _, _, _ = _write_inference_bank(tmp_path)
    table = tmp_path / "features.csv"
    rows = table.read_text().splitlines()
    rows[1] = "1000,,,"
    rows[5] = "1004,0.1,,0.5"
    rows[-1] = "1179,0.6,0.1,"
    table.write_text("\n".join([rows[0], *reversed(rows[1:])]) + "\n")
    bundle = tmp_path / "prepared"
    score_modules(config)
    expected = {p.name: p.read_bytes() for p in bundle.iterdir()}
    config["module_data"]["batch_size"] = 11
    score_modules(config)
    assert expected == {p.name: p.read_bytes() for p in bundle.iterdir()}


def test_small_batch_profile_changes_only_batch_size():
    from pathlib import Path

    from trace_agent.runtime.config import load_config

    configs = Path(__file__).resolve().parents[2] / "configs"
    path = configs / "trained_models/survival-balanced.yaml"
    baseline = load_config(path)
    small = load_config(path, profile_path=configs / "profiles/low-memory.yaml")
    baseline.pop("_meta")
    small.pop("_meta")
    baseline["module_data"]["batch_size"] = 128
    assert small == baseline


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_inference_uses_independent_prediction_batches(tmp_path, monkeypatch, task):
    config, _, _, features, models = _write_inference_bank(tmp_path, task=task)
    baseline = score_module_features(features, models, task=task)
    config["module_data"].update(batch_size=11, prediction_batch_size=53)
    calls = []
    predict = ModuleModel.predict

    def track(model, matrix):
        calls.append(len(matrix))
        return predict(model, matrix)

    monkeypatch.setattr(ModuleModel, "predict", track)
    score_modules(config)
    assert max(calls) == 53
    actual = load_module_score_bundle(tmp_path / "prepared", prefix="cohort", task=task)
    for field in ("scores", "pred_mask", "availability"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(baseline, field))


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_inference_streams_scores_without_mapping_an_extra_array(tmp_path, monkeypatch, task):
    from pathlib import Path

    config, _, _, _, _ = _write_inference_bank(tmp_path, task=task)
    config["module_data"].update(batch_size=11, prediction_batch_size=256)
    writes = []
    initialize = np.memmap.__new__

    def track(cls, filename, *args, **kwargs):
        if kwargs.get("mode") in {"w+", "r+"}:
            writes.append(Path(filename).name)
        return initialize(cls, filename, *args, **kwargs)

    monkeypatch.setattr(np.memmap, "__new__", staticmethod(track))
    score_modules(config)
    assert sorted(writes) == ["features-0", "scores"]
    assert not list((tmp_path / "prepared").glob(".scoring-*"))
    actual = load_module_score_bundle(tmp_path / "prepared", prefix="cohort", task=task)
    assert actual.scores.flags.c_contiguous and actual.pred_mask.flags.c_contiguous
    np.testing.assert_array_equal(actual.pred_mask, np.isfinite(actual.scores))


def test_streamed_validation_failure_keeps_existing_bundle(tmp_path, monkeypatch):
    from trace_agent.training.modules import score_bundle

    config, *_ = _write_inference_bank(tmp_path)
    config["module_data"]["batch_size"] = 13
    score_modules(config)
    directory = tmp_path / "prepared"
    original = {p.name: p.read_bytes() for p in directory.iterdir()}
    original_pair = score_bundle._score_pair

    def corrupt(*args, **kwargs):
        original_pair(*args, **kwargs)
        scores = args[6]
        scores[-1] = np.inf

    monkeypatch.setattr(score_bundle, "_score_pair", corrupt)
    monkeypatch.setattr(score_bundle, "_SCORE_BLOCK_BYTES", 64, raising=False)
    with pytest.raises(ValueError, match="infinite"):
        score_modules(config)
    assert original == {p.name: p.read_bytes() for p in directory.iterdir()}
