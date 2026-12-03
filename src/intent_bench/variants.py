"""One-factor probes of a workload's declared logical dimensions."""
from dataclasses import dataclass, field, replace
from typing import Mapping

@dataclass(frozen=True)
class ShapeSemantics:
    axes: Mapping[str, str]
    dtype: str
    defaults: Mapping[str, int] = field(default_factory=dict)
    multiples: Mapping[str, int] = field(default_factory=dict)
    batch_axis: str | None = None
    dtypes: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.dtype or set(self.axes.values()) - {"batch", "reduction", "feature"}:
            raise ValueError("declare the primary dtype and a semantic role for each axis")
        if self.batch_axis and self.axes.get(self.batch_axis) != "batch":
            raise ValueError(f"{self.batch_axis}: expected a batch axis")
        if set(self.multiples) - self.axes.keys() or any(n < 1 for n in self.multiples.values()):
            raise ValueError("multiples must be positive and refer to declared axes")


def case_variants(primary, spec):
    params = {**spec.defaults, **primary.parameters}
    yield replace(primary, primary_case=primary.name, variant="primary")
    seen = [params]

    def probe(label, changes):
        values = {**params, **changes}
        if values not in seen:
            seen.append(values)
            yield replace(primary, name=f"{primary.name}~{label}", parameters=values,
                          primary_case=primary.name, variant=label)

    for key, role in spec.axes.items():
        n = params.get(key)
        if type(n) is not int or n < 1:
            raise ValueError(f"{primary.name}: expected positive integer extent for {key}, got {n!r}")
        unit = spec.multiples.get(key, 1)
        groups = max(1, n // unit)
        odd = groups - 1 if groups >= 4 and groups % 2 == 0 else groups + 1 + (groups % 2)
        yield from probe(f"{role}-{key}-nonpow2", {key: max(3, odd) * unit})
        if role == "reduction" or (role == "feature" and "reduction" not in spec.axes.values()):
            tail = groups - 3 if groups >= 7 else groups + 3
            yield from probe(f"{role}-{key}-tail3", {key: tail * unit})
    if spec.batch_axis is not None:
        n = params[spec.batch_axis] if spec.batch_axis else 1
        ranks = ((), (2, max(1, n // 2))) if spec.batch_axis else ((2,), (2, 2))
        for shape in ranks:
            yield from probe(f"batch-rank{len(shape)}", {"batch_shape": shape})
    for dtype in spec.dtypes:
        if dtype != params.get("dtype", spec.dtype):
            yield from probe(f"dtype-{dtype}", {"dtype": dtype})


def expand(workload):
    spec = workload.variant_semantics
    if spec is None:
        raise ValueError(f"{workload.name}: missing workload shape semantics")
    return replace(workload, cases=[variant for primary in workload.cases
                                    for variant in case_variants(primary, spec)])


def select_variants(workload, selectors):
    expanded = expand(workload)
    if not selectors:
        return expanded
    def keys(c):
        return {c.name, c.primary_case, f"{c.primary_case}~{c.variant}"}
    unknown = set(selectors) - set().union(*(keys(c) for c in expanded.cases))
    if unknown:
        raise ValueError(f"unknown variant cases: {sorted(unknown)}")
    return replace(expanded, cases=[c for c in expanded.cases if keys(c).intersection(selectors)])
