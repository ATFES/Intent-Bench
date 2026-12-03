from functools import partial
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_exit_names, v2_implementation_names
from ..implementations.mojo import NAMES
from ..implementations.v2_program import bind
from ..model import Case, Implementation, Workload
from ..providers import provider_implementations
from ._variant_inputs import cast_primary, row_shape


def inputs(name, case, seed):
    rng = np.random.default_rng(seed)
    m, n = case.parameters["rows"], case.parameters["columns"]
    shape = row_shape(case.parameters)
    data = {key: rng.normal(size=shape).astype("float32") for key in ("a", "b", "c")}
    data["d"] = np.abs(rng.normal(size=shape)).astype("float32")
    if name == "embedding":
        data["indices"] = rng.integers(0, m, size=m // 2 + 1, dtype="int64")
    if name == "histogram":
        data["indices"] = rng.integers(-2, n + 2, size=m * n, dtype="int64")
    if name == "jagged_mean":
        data["a"] = rng.normal(size=(m * 3, n)).astype("float32")
        data["offsets"] = np.arange(m + 1, dtype="int64") * 3
    if name == "csr_spmv":
        data["a"] = rng.normal(size=m * 4).astype("float32")
        data["b"] = rng.normal(size=n).astype("float32")
        data["indices"] = rng.integers(0, n, size=m * 4, dtype="int64")
        data["offsets"] = np.arange(m + 1, dtype="int64") * 4
    return cast_primary(data, "float32", case.parameters.get("dtype", "float32"))


def reference(name, case, x):
    a = x["a"]
    m, n = case.parameters["rows"], case.parameters["columns"]
    dt = a.dtype
    if name == "relu":
        return np.maximum(a, 0)
    if name == "swiglu":
        return a / (1 + np.exp(-a)) * x["b"]
    if name == "transpose":
        return a.T.copy()
    if name == "embedding":
        return a[x["indices"]]
    if name == "prefix_sum":
        return np.cumsum(a, axis=-1, dtype=dt)
    if name == "jagged_mean":
        return np.stack([a[x["offsets"][i] : x["offsets"][i + 1]].mean(0) for i in range(m)])
    if name == "csr_spmv":
        return np.array(
            [
                np.dot(
                    a[x["offsets"][i] : x["offsets"][i + 1]],
                    x["b"][x["indices"][x["offsets"][i] : x["offsets"][i + 1]]],
                )
                for i in range(m)
            ],
            dtype=dt,
        )
    if name == "histogram":
        ids = x["indices"]
        return np.bincount(ids[(ids >= 0) & (ids < n)], minlength=n).astype(dt)
    if name == "adamw":
        s = (lambda v: np.float64(np.float32(v))) if dt == np.float64 else np.float32
        first = s(0.9) * x["c"] + s(0.1) * x["b"]
        second = s(0.999) * x["d"] + s(0.001) * x["b"] ** 2
        output = a * s(1 - 0.001 * 0.01) - s(0.001) * (first / s(0.1)) / (
            np.sqrt(second / s(0.001)) + s(1e-8)
        )
        return output, first, second
    raise ValueError(name)


def register(suite):
    v2_impls = v2_implementation_names()
    for name in NAMES:
        wname = "cpu/" + name
        extra = v2_impls if name == "histogram" else []
        suite.register(
            name=wname,
            family="cpu",
            factory="intent_bench.workloads.cpu:build",
            argument=name,
            tags=(wname,),
            implementations=extra,
            oracle=f"intent_bench.workloads.cpu:reference({name})",
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "cpu/" + name
    implementations = provider_implementations(wname)
    if name == "histogram":

        def prepare_bins(backend, case, x, env):
            device = resolve_backend_device(env, backend, is_v2_exit=True)
            indices = x["indices"]
            if device != "cpu":
                indices = transfer_to_device(indices, device)
            result = bind("histogram_from_indices", backend, (indices, case.parameters["columns"]), env, device)
            if device.startswith("cuda"):
                get = result.result
                result.result = lambda: get().cpu().numpy()
            return result

        for backend in v2_exit_names():
            key = "intent-v2:" + backend
            implementations[key] = Implementation(key, partial(prepare_bins, backend))
    return Workload(
        wname,
        [Case("small", {"rows": 16, "columns": 32}), Case("large", {"rows": 512, "columns": 1024})],
        lambda case, seed: inputs(name, case, seed),
        implementations,
        oracle=lambda case, x: reference(name, case, x),
        family="cpu/" + name,
    )
