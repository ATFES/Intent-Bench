"""Declarative scoreboard candidate resolution and strongest-reference row builder."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from compilerinfra_bench import (
    CandidateMeasurement,
    StrongestReferenceSelection,
    select_strongest_reference,
)

SCOREBOARD_FIELDS = (
    "device",
    "exit",
    "workload",
    "case",
    "mode",
    "v2_us",
    "reference",
    "reference_us",
    "reference_env",
    "ratio",
    "classification",
    "eager_reference",
    "eager_us",
    "inductor_status",
    "inductor_us",
    "inductor_note",
    "reason",
    "detail",
    "other_contract",
    "other_us",
    "default_v2_us",
    "before_v2_us",
    "before_reference_us",
    "v2_round_quartiles_us",
    "reference_round_quartiles_us",
    "v2_iqr_us",
    "reference_iqr_us",
    "ratio_low",
    "ratio_high",
    "median_only",
    "measurement_batch",
)


def infer_semantic_tier(mode: str, case_name: str) -> str:
    """Map scoreboard row mode / case to declarative `SemanticTier.tier`."""
    if case_name == "subnormal_ftz":
        return "subnormal_ftz"
    if "SDPA" in mode or "afn" in mode:
        return "sdpa"
    return "default"


def scoreboard_candidates_for(
    workload_name: str,
    *,
    device_kind: str,
    tier: str = "default",
    case_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return all declared same-device mature references for `workload_name` without per-workload hardcoding."""
    from .providers import providers
    from .registry import workloads

    wmap = workloads()
    decl = wmap.get(workload_name)
    tags = decl.tags if decl is not None and decl.tags else (workload_name,)
    prov = providers()
    candidates = prov.reference_candidates_for(
        tags,
        device_kind=device_kind,
        tier=tier,
        case_name=case_name,
    )
    seen = {c["implementation"] for c in candidates}
    claimed_for_tags = {claim.implementation for _, claim in prov.claims_for(tags)}
    registered_impls = decl.metadata.get("implementations", ()) if decl is not None else ()
    for impl_name in registered_impls:
        if (
            impl_name in seen
            or impl_name in claimed_for_tags
            or impl_name.startswith(("intent", "reference:", "oracle"))
        ):
            continue
        info = prov.describe_implementation(impl_name)
        if info is not None and device_kind in info.get("device_kinds", ()):
            candidates.append(
                {
                    "implementation": impl_name,
                    "provider": info["provider"],
                    "category": info.get("category", "library"),
                    "description": info.get("description", ""),
                }
            )
            seen.add(impl_name)
    return candidates


def format_scoreboard_row(
    selection: StrongestReferenceSelection,
    *,
    device: str,
    exit_name: str,
    workload: str,
    case: str,
    mode: str = "作者默认",
    batch: str = "r8-strongest-ref",
    previous: Mapping[str, Any] | None = None,
    reason: str = "",
    detail: str = "",
    other_contract: str = "",
    other_us: Any = "",
) -> dict[str, Any]:
    """Serialize a `StrongestReferenceSelection` into the standard scoreboard CSV schema."""
    prev = dict(previous) if previous else {}
    cls_zh = selection.classification_zh or "无有效对照"
    if selection.ratio is not None:
        med_only = "快" if selection.ratio < 0.95 else ("慢" if selection.ratio > 1.05 else "平")
    else:
        med_only = ""
    return {
        "device": device,
        "exit": exit_name,
        "workload": workload,
        "case": case,
        "mode": mode,
        "v2_us": selection.v2_us,
        "reference": selection.reference,
        "reference_us": "" if selection.reference_us is None else selection.reference_us,
        "reference_env": device if selection.reference else "",
        "ratio": "" if selection.ratio is None else selection.ratio,
        "classification": cls_zh,
        "eager_reference": selection.eager_reference,
        "eager_us": "" if selection.eager_us is None else selection.eager_us,
        "inductor_status": selection.compiled_status,
        "inductor_us": "" if selection.compiled_us is None else selection.compiled_us,
        "inductor_note": selection.compiled_note,
        "reason": reason if selection.classification == "unpaired" else "",
        "detail": detail if selection.classification == "unpaired" else "",
        "other_contract": other_contract,
        "other_us": other_us,
        "default_v2_us": prev.get("default_v2_us") or selection.v2_us,
        "before_v2_us": prev.get("before_v2_us", ""),
        "before_reference_us": prev.get("before_reference_us", ""),
        "v2_round_quartiles_us": json.dumps(selection.v2_round_quartiles_us, separators=(",", ":")),
        "reference_round_quartiles_us": (
            json.dumps(selection.reference_round_quartiles_us, separators=(",", ":"))
            if selection.reference_round_quartiles_us
            else ""
        ),
        "v2_iqr_us": selection.v2_iqr_us,
        "reference_iqr_us": "" if selection.reference_iqr_us is None else selection.reference_iqr_us,
        "ratio_low": "" if selection.ratio_low is None else selection.ratio_low,
        "ratio_high": "" if selection.ratio_high is None else selection.ratio_high,
        "median_only": med_only,
        "measurement_batch": batch,
    }


def evaluate_scoreboard_row(
    v2_rounds_us: Sequence[Sequence[float]],
    candidates: Sequence[CandidateMeasurement],
    *,
    device: str,
    exit_name: str,
    workload: str,
    case: str,
    mode: str = "作者默认",
    batch: str = "r8-strongest-ref",
    previous: Mapping[str, Any] | None = None,
    reason: str = "",
    detail: str = "",
    other_contract: str = "",
    other_us: Any = "",
) -> tuple[StrongestReferenceSelection, dict[str, Any]]:
    short_limit = 8.0 if device == "5090d" else 0.0
    resolution = 2.1 if device == "5090d" else 0.0
    sel = select_strongest_reference(
        v2_rounds_us,
        candidates,
        short_limit=short_limit,
        resolution=resolution,
    )
    row = format_scoreboard_row(
        sel,
        device=device,
        exit_name=exit_name,
        workload=workload,
        case=case,
        mode=mode,
        batch=batch,
        previous=previous,
        reason=reason,
        detail=detail,
        other_contract=other_contract,
        other_us=other_us,
    )
    return sel, row
