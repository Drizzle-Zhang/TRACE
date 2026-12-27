from pathlib import Path

import pytest

from trace_agent.runtime.config import load_config
from trace_agent.runtime.selection import select_endpoints

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "task, filename, count",
    [("prevalent", "prevalent.csv", 420), ("survival", "risk_prediction.csv", 634)],
)
@pytest.mark.parametrize("priority", ["performance", "balanced", "cost"])
def test_trained_configs_use_task_specific_lists_and_allow_all_endpoints(task, filename, count, priority):
    path = ROOT / f"configs/trained_models/{task}-{priority}.yaml"
    config = load_config(path)
    resource = ROOT / "resources/endpoints" / filename
    assert config["output"]["disease_selection_file"] == str(resource)
    codes = resource.read_text(encoding="utf-8").splitlines()[1:]
    assert len(set(codes)) == len(codes) == count
    for variant in path.parent.glob(f"{task}-{priority}-consistency*.yaml"):
        assert load_config(variant)["output"]["disease_selection_file"] == str(resource)
    model = (codes[-1], "OTHER", codes[0])
    selected = select_endpoints(config, model)
    assert selected.endpoints == (codes[-1], codes[0])
    assert selected.indices.tolist() == [0, 2]
    full = load_config(path, profile_path=ROOT / "configs/profiles/all-endpoints.yaml")
    assert select_endpoints(full, model).endpoints == model
    assert full["planner"] == config["planner"]
    assert full["artifacts"] == config["artifacts"]


def test_prevalent_only_diseases_are_not_reported_as_incident():
    prevalent = load_config(ROOT / "configs/trained_models/prevalent-balanced.yaml")
    risk = load_config(ROOT / "configs/trained_models/survival-balanced.yaml")
    prevalent_only = ("AB1_BACTINF_NOS", "E4_DM1", "E4_DM1NOCOMP", "I9_HYPTENSHR", "I9_HYPTENSRD")
    model = (*prevalent_only, "DM_KETOACIDOSIS", "E4_DM2PERIPH", "AB1_CANDIDIASIS")
    assert select_endpoints(prevalent, model).endpoints == (*prevalent_only, "AB1_CANDIDIASIS")
    assert select_endpoints(risk, model).endpoints == ("AB1_CANDIDIASIS",)


def test_default_risk_selection_includes_all_nine_mortality_endpoints():
    config = load_config(ROOT / "configs/trained_models/survival-balanced.yaml")
    mortality = (
        "AllCauseDeath",
        "ChapterI",
        "ChapterII",
        "ChapterIV",
        "ChapterV",
        "ChapterVI",
        "ChapterIX",
        "ChapterX",
        "ChapterXI",
    )
    assert select_endpoints(config, mortality).endpoints == mortality


@pytest.mark.parametrize(
    "content, error",
    [
        ("disease\nD1\n", "single column"),
        ("endpoint\nD1\n D1\n", "duplicate endpoint"),
        ("endpoint\nD1\n \n", "non-empty endpoint"),
        ("endpoint\nD1,D2\n", "one non-empty endpoint"),
        ("endpoint\n", "No endpoints"),
        ("endpoint\nd1\n", "No endpoints"),
    ],
)
def test_invalid_disease_selection_never_falls_back_to_all_endpoints(tmp_path, content, error):
    path = tmp_path / "selection.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        select_endpoints({"output": {"disease_selection_file": path}}, ("D1", "D2"))
