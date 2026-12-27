"""Select reported endpoints in model order without changing model inputs."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from trace_agent.contracts.consistency import ConsistencyResult
from trace_agent.contracts.planning import PlanningResult
from trace_agent.contracts.scores import RiskProfile


@dataclass(frozen=True)
class EndpointSelection:
    endpoints: tuple[str, ...]
    indices: np.ndarray

    def _profile(self, profile: RiskProfile) -> RiskProfile:
        if tuple(profile.endpoints[i] for i in self.indices) != self.endpoints:
            raise ValueError("risk profile endpoint order differs from the selected model columns")
        return replace(
            profile,
            endpoints=self.endpoints,
            raw_scores=profile.raw_scores[:, self.indices],
            calibrated_scores=(
                None if profile.calibrated_scores is None else profile.calibrated_scores[:, self.indices]
            ),
            valid_mask=profile.valid_mask[:, self.indices],
            horizon_risks={name: values[:, self.indices] for name, values in profile.horizon_risks.items()},
            metadata=self._select_details(profile.metadata, profile.raw_scores.shape),
        )

    def _select_details(self, details: Mapping[str, Any], shape: tuple[int, ...]) -> dict[str, Any]:
        # Include endpoint-aligned logits, standardized risks and evidence counts.
        return {
            key: value[:, self.indices] if isinstance(value, np.ndarray) and value.shape == shape else value
            for key, value in details.items()
        }

    def project_planning(self, planning: PlanningResult) -> PlanningResult:
        """Keep all actions and module states, selecting only the reported risk columns."""
        return replace(
            planning,
            final_profile=self._profile(planning.final_profile),
            trajectory=tuple(
                replace(step, risk_profile=self._profile(step.risk_profile)) for step in planning.trajectory
            ),
        )

    def project_consistency(self, result: ConsistencyResult) -> ConsistencyResult:
        return replace(
            result,
            kg_scores=result.kg_scores[:, self.indices],
            feature_scores=result.feature_scores[:, self.indices],
            evidence_scores=result.evidence_scores[:, self.indices],
            combined_scores=result.combined_scores[:, self.indices],
            strategy_masks={key: mask[:, self.indices] for key, mask in result.strategy_masks.items()},
            details=self._select_details(result.details, result.combined_scores.shape),
        )


def select_endpoints(config: Mapping[str, Any], endpoints: Sequence[str]) -> EndpointSelection:
    """Intersect the configured endpoint list with the active task's model codes."""
    output = config.get("output", {})
    if not isinstance(output, Mapping):
        raise TypeError("config.output must be a mapping")
    path = output.get("disease_selection_file")
    if path is None:
        return EndpointSelection(tuple(endpoints), np.arange(len(endpoints)))
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("output.disease_selection_file must be a CSV path or null")

    requested: set[str] = set()
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if next(reader, None) != ["endpoint"]:
            raise ValueError(f"{path} must have a single column named 'endpoint'")
        for row in reader:
            if len(row) != 1 or not row[0].strip():
                raise ValueError(f"{path} line {reader.line_num} must contain one non-empty endpoint")
            name = row[0].strip()
            if name in requested:
                raise ValueError(f"{path} line {reader.line_num} contains duplicate endpoint {name!r}")
            requested.add(name)
    indices = np.array([i for i, name in enumerate(endpoints) if name in requested], dtype=np.intp)
    if not indices.size:
        raise ValueError(f"No endpoints in {path} match this model. Check the endpoint codes.")
    return EndpointSelection(tuple(endpoints[i] for i in indices), indices)
