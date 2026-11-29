"""Dynamic product exit discovery and device resolution for Intent-Bench."""

from __future__ import annotations

from functools import cache

from compilerinfra_bench import ExitSpec, discover_product_exits, resolve_device_for_kind

from .model import EnvironmentUnavailable

_BASELINE_DEVICE_KINDS: dict[str, str] = {
    "ggml": "cpu",
    "aten:cpu": "cpu",
    "inductor:cpu": "cpu",
    "vllm:cpu": "cpu",
    "mojo": "cpu",
    "weft": "cpu",
    "cnnl": "mlu",
    "cub": "cuda",
    "triton": "cuda",
    "cutile": "cuda",
}


@cache
def _default_product_exits() -> dict[str, ExitSpec]:
    return discover_product_exits("intentdsl", library_env="INTENTDSL_LIBRARY")


def product_exits(env=None) -> dict[str, ExitSpec]:
    """Return declared IntentDSL V2 exits, respecting candidate library/configuration when provided."""
    if env is not None:
        ci_opts = env.options.get("compilerinfra", {})
        lib = ci_opts.get("library")
        cfg = ci_opts.get("configuration")
        if lib is not None or cfg is not None:
            return discover_product_exits(
                "intentdsl",
                library=lib,
                library_env="INTENTDSL_LIBRARY",
                configuration=cfg,
            )
    return _default_product_exits()


def v2_exit_names(env=None) -> tuple[str, ...]:
    return tuple(product_exits(env).keys())


def v2_implementation_names(env=None) -> list[str]:
    return [f"intent-v2:{name}" for name in product_exits(env)]


def resolve_backend_device(env, backend_or_impl: str | None = None, *, is_v2_exit: bool = False) -> str:
    """Resolve and validate the execution device from product exit device_kind or baseline kind."""
    requested = env.device
    if backend_or_impl is None:
        if requested == "auto":
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return requested

    if backend_or_impl.startswith("intent-v2:") or is_v2_exit:
        raw_exit = backend_or_impl.removeprefix("intent-v2:")
        exits = product_exits(env)
        spec = exits.get(raw_exit)
        if spec is None:
            # Handle configuration-specialized variants such as bangc-direct / bangc-double.
            base_exit = raw_exit.split("-", 1)[0]
            spec = exits.get(base_exit)
        if spec is None:
            raise EnvironmentUnavailable(f"unknown product exit {raw_exit!r}")
        device, err = resolve_device_for_kind(requested, spec.device_kind, label=backend_or_impl)
        if err is not None:
            raise EnvironmentUnavailable(err)
        return device

    if backend_or_impl in _BASELINE_DEVICE_KINDS:
        device, err = resolve_device_for_kind(
            requested, _BASELINE_DEVICE_KINDS[backend_or_impl], label=backend_or_impl
        )
        if err is not None:
            raise EnvironmentUnavailable(err)
        return device

    if requested == "auto":
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if backend_or_impl == "inductor" and requested.startswith("mlu:"):
        raise EnvironmentUnavailable("inductor requires a CPU or CUDA environment")
    return requested
