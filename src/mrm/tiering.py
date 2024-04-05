"""SR 11-7 tier assessment.

Reads configs/mrm_tiers.yaml and scores a model's answers to a fixed
rubric. Higher-materiality models land in Tier 1 and pull mandatory
challenger + validator + CRO sign-off.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TierResult:
    tier: str
    score: int
    label: str
    required_signoffs: list[str]
    challenger_required: bool
    review_cadence_months: int


def load_config(path: str | Path = "configs/mrm_tiers.yaml") -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def assess(answers: dict[str, bool], config: dict | None = None) -> TierResult:
    """Score answers against the assessment rubric.

    answers keys are the rubric factors from mrm_tiers.yaml; bool values
    indicate whether the factor applies.
    """
    if config is None:
        config = load_config()
    rubric = config["assessment_rubric"]
    tiers = config["tiers"]

    score = 0
    for k, v in answers.items():
        if v and k in rubric and k not in {"tier_1_min", "tier_2_min"}:
            score += rubric[k]

    if score >= rubric["tier_1_min"]:
        tier_key = "tier_1"
    elif score >= rubric["tier_2_min"]:
        tier_key = "tier_2"
    else:
        tier_key = "tier_3"

    tcfg = tiers[tier_key]
    return TierResult(
        tier=tier_key,
        score=score,
        label=tcfg["label"],
        required_signoffs=list(tcfg["required_signoffs"]),
        challenger_required=bool(tcfg.get("challenger_required", False)),
        review_cadence_months=int(tcfg["review_cadence_months"]),
    )
