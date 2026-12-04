from dataclasses import replace
from types import SimpleNamespace

import pytest

from intent_bench import Case, ShapeSemantics, Workload
from intent_bench.request import RunRequest
from intent_bench.results import variant_comparisons
from intent_bench.service import resolve_workload
from intent_bench.variants import case_variants


def test_select_one_factor_at_a_time(monkeypatch):
    primary = Case("rows", {"n": 64, "k": 256})
    spec = ShapeSemantics({"n": "batch", "k": "reduction"}, "float32",
                          multiples={"k": 8}, batch_axis="n", dtypes=("float16", "float32"))
    wl = Workload("sample", [primary], lambda *args: (), {}, variant_semantics=spec)
    monkeypatch.setattr("intent_bench.loading.load_workload", lambda _: wl)
    request = RunRequest("sample", ("unit",))
    assert resolve_workload(request).cases == [primary]
    expanded = resolve_workload(replace(request, variants=True)).cases
    assert all(c.primary_case == "rows" for c in expanded)
    assert [c.parameters["batch_shape"] for c in expanded if "batch_shape" in c.parameters] == [(), (2, 32)]
    odd, tail = [c for c in expanded if c.variant.startswith("reduction-")]
    assert odd.parameters["k"] == 31 * 8 and tail.parameters["k"] == 29 * 8
    for c in expanded[1:]:
        assert sum(primary.parameters.get(k) != v for k, v in c.parameters.items()) == 1
    assert resolve_workload(replace(request, variants=True, cases=(tail.name,))).cases == [tail]
    assert resolve_workload(replace(request, variants=True, cases=("rows~primary",))).cases == [expanded[0]]
    with pytest.raises(ValueError, match="positive integer extent"):
        list(case_variants(Case("invalid", {"n": 2}), spec))


def test_registry_reports_where_semantics_are_missing(monkeypatch):
    from intent_bench.registry import build_registry
    from intent_bench.workloads.semantics import SEMANTICS

    monkeypatch.delitem(SEMANTICS, "relu")
    with pytest.raises(ValueError, match=r"elementwise\.py:\d+: relu: missing workload shape semantics"):
        build_registry(exits={"weft": "cpu"})


def test_variant_scaling_needs_a_checked_pair_on_the_same_machine():
    from intent_bench.results import _variant_groups

    def row(impl, case, ms):
        return dict(workload="unit", implementation=impl, baseline="torch", case=case,
                    scope="operator", device="cpu", status="passed", correctness="passed",
                    method=impl, median_ms=ms, metadata=dict(primary_case="main", variant=case,
                                                              machine="cpu0", threads=1))
    primary, variant = row("unit", "main", 2), row("unit", "odd", 6)
    primary["metadata"]["variant"] = "primary"
    ref, ref_var = row("torch", "main", 3), row("torch", "odd", 3)
    rows = [primary, variant, ref, ref_var]
    assert variant_comparisons(rows)[0]["relative_scaling"] == pytest.approx(1 / 3)
    assert not variant_comparisons(rows)[0]["overhead_dominated"]
    assert list(dict(_variant_groups(variant_comparisons(rows)))) == ["Reference floor unavailable"]
    ref_var["metadata"]["reference_call_overhead_us"] = 3000
    result = variant_comparisons(rows)[0]
    assert result["overhead_dominated"] and result["floor_source"] == "empty_batch"
    assert list(dict(_variant_groups([result]))) == ["Reference overhead or timer resolution"]
    ref_var["metadata"].pop("reference_call_overhead_us")
    ref_var["metadata"]["timer_floor_us"] = 3001
    assert variant_comparisons(rows)[0]["floor_source"] == "timer_resolution"
    ref_var["metadata"]["machine"] = "another"
    assert variant_comparisons(rows)[0]["relative_scaling"] is None
    assert list(dict(_variant_groups(variant_comparisons(rows)))) == ["No comparable timing"]
    assert not variant_comparisons(rows)[0]["overhead_dominated"]
    variant["status"] = "unsupported"
    assert variant_comparisons(rows)[0]["status"] == "unsupported"


def test_rejected_view_requires_an_input_signature_mismatch():
    from intent_bench.implementations.v2_program import _view_rejection

    runtime = SimpleNamespace(inspect=lambda value: value)
    spec = dict(direction="In", dtype="f32", dims=("M", "N"), name="x")
    kernel = SimpleNamespace(args=[spec], compiler=SimpleNamespace(runtime=lambda *_: runtime))
    x = SimpleNamespace(shape=(5, 7), dtype="f32")
    message = _view_rejection(kernel, None, [x], ValueError("invalid view for output"))
    assert message is None
    x.shape = (7,)
    assert "expected f32('M', 'N')" in _view_rejection(kernel, None, [x], ValueError("invalid view for x"))
    assert _view_rejection(kernel, None, [x], RuntimeError("lowering failed")) is None
