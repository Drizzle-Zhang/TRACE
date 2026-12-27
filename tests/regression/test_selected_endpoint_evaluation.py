"""Scoring labels keep the model's full axis when predictions use a disease list."""

import json

import numpy as np
import pytest

from tests.unit.test_consistency_workflow import _inputs
from trace_agent.cli.consistency_workflow import apply_consistency, calibrate_consistency
from trace_agent.cli.operations import evaluate


@pytest.mark.parametrize("task", ["prevalent", "longitudinal"])
def test_selected_predictions_use_matching_full_cohort_outcomes(tmp_path, task):
    config = _inputs(tmp_path, task, endpoints=("D2",))
    # Keep the single-column predictions, but prepend a masked outcome to the cohort.
    np.save(tmp_path / "cohort_diseases.npy", ["D1", "D2"])
    targets = ("y", "y_mask") if task == "prevalent" else ("event", "time", "signed_time", "label_mask")
    scores = "oof_probs" if task == "prevalent" else "scores"
    for name in (scores, "pred_mask"):
        path = tmp_path / f"cohort_{name}.npy"
        np.save(path, np.repeat(np.load(path), 2, axis=-1))
    for name in targets:
        path = tmp_path / f"cohort_{name}.npy"
        selected = np.load(path)
        np.save(path, np.concatenate([np.zeros_like(selected), selected], axis=-1))
    selection = tmp_path / "selection.csv"
    selection.write_text("endpoint\nD2\n", encoding="utf-8")
    config["output"]["disease_selection_file"] = str(selection)
    config["consistency"].update(threshold_points=2, joint_grid_points=2, max_finalists=2)

    rules = json.loads(calibrate_consistency(config).read_text())
    assert rules["endpoints"] == ["D2"]
    with np.load(apply_consistency(config)) as applied:
        assert applied["endpoints"].tolist() == ["D2"]
    report = json.loads(evaluate(config).read_text())
    assert report["endpoint_order"] == ["D2"]
    baseline = report["consistency"]["baseline"]
    assert [row["endpoint"] for row in baseline["endpoints"]] == ["D2"]
    if task == "longitudinal":
        metrics = report["horizons"]["5y"]
        assert metrics["n_known_outcomes"] == baseline["n_valid"] == 2
        assert metrics["n_unknown_outcomes"] == 1
        assert metrics["endpoints"][0]["positive"] == 1
    else:
        assert report["n_valid"] == baseline["n_valid"] == 3
        assert report["consistency"]["filtered"]["micro"]["f1"] == 1.0

    # A different endpoint with the same output width must not silently inherit these scores.
    selection.write_text("endpoint\nD1\n", encoding="utf-8")
    for operation in (evaluate, calibrate_consistency):
        with pytest.raises(ValueError, match="endpoint.*order"):
            operation(config)
