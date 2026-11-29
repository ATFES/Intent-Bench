"""Measurement and declarative query adapter for CompilerInfra products."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from compilerinfra_bench import WorkloadDeclaration, parse_exits_mapping

from .discovery import describe_implementation
from .environments import load_environment
from .exits import override_product_exits, product_exits
from .model import Measurement
from .registry import build_registry, workloads
from .request import RunRequest
from .service import run


def _resolve_suite_and_exits(raw_exits: Any):
    if raw_exits is None:
        return workloads(), product_exits()
    parsed = parse_exits_mapping(raw_exits, origin="compilerinfra-agent")
    if parsed == product_exits():
        return workloads(), parsed
    return build_registry(parsed), parsed


def bench_list(
    *,
    exits: Any = None,
    family: str | None = None,
    exit: str | None = None,
    device_kind: str | None = None,
) -> dict[str, Any]:
    suite, parsed_exits = _resolve_suite_and_exits(exits)
    entries = suite.list_entries(
        exits=parsed_exits,
        family=family,
        exit_filter=exit,
        device_kind=device_kind,
    )
    return {
        "count": len(entries),
        "exits": {
            k: {"device_kind": v.device_kind, "at": v.at, "valid": v.valid}
            for k, v in parsed_exits.items()
        },
        "workloads": entries,
    }


def bench_describe(*, workload: str, exits: Any = None) -> dict[str, Any]:
    suite, parsed_exits = _resolve_suite_and_exits(exits)
    with override_product_exits(parsed_exits):
        entry = suite.describe_entry(workload, exits=parsed_exits)
        decl: WorkloadDeclaration = suite[workload]
        if "case" in decl.metadata:
            cases = [{"name": decl.metadata["case"], "parameters": {}}]
        else:
            built = decl.build()
            cases = [{"name": c.name, "parameters": dict(c.parameters)} for c in built.cases]
        descriptions = decl.metadata.get("implementation_descriptions", {})
        entry["cases"] = cases
        entry["implementation_details"] = [
            {
                **describe_implementation(item),
                **({"description": descriptions[item]} if item in descriptions else {}),
            }
            for item in entry["implementations"]
        ]
    return entry


def measure(candidate):
    selection = candidate["workload"]
    env = load_environment(selection.get("environment"))
    if env.transport == "ssh":
        raise ValueError(
            "open and measure the installed candidate on the execution host"
        )
    options = {
        **env.options,
        "compilerinfra": {
            "library": candidate["library"],
            "configuration": candidate["configuration"],
            "candidate": candidate["candidate"],
            "artifact_file": candidate.get("artifact_file"),
        },
    }
    if "row_id" in selection:
        options["compilerinfra"]["row_id"] = selection["row_id"]
    env = replace(env, python=candidate["python"], options=options)
    request = RunRequest(
        selection["name"],
        tuple(selection["implementations"]),
        env,
        Measurement(**selection.get("measurement", {})),
        baseline=selection.get("baseline"),
        cases=tuple(selection["cases"]),
        output=Path(candidate["output_dir"]),
    )
    outcome = run(request)
    result = {"directory": str(outcome.directory), "exit_code": outcome.exit_code}
    if candidate.get("artifact_file"):
        from .results import record

        result["measurements"] = []
        for raw in outcome.results:
            row = raw if isinstance(raw, dict) else record(raw)
            actual = row["metadata"].get("selection")
            if not isinstance(actual, dict) or "runtime_identity" not in actual:
                continue
            result["measurements"].append(
                dict(
                    measurement_receipt=row["metadata"].get("measurement_receipt"),
                    case=row["case"],
                    status=row["status"],
                    runtime_identity=actual.get("runtime_identity"),
                    row_id=actual.get("winner_row_id"),
                    artifact_sha256=actual.get("artifact_sha256"),
                    measured_ns=(
                        row["median_ms"] * 1e6 if row["median_ms"] is not None else None
                    ),
                )
            )
    return result
