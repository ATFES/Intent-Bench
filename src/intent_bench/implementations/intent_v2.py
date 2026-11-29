"""Convert a public V2 prepared call to the Bench operator protocol across all product exits."""

from __future__ import annotations

from functools import partial
import numpy as np

from ..exits import resolve_backend_device, v2_exit_names
from ..model import Implementation
from .v2_program import bind_definition


def prepare(definition, args, env, backend="triton"):
    device = resolve_backend_device(env, backend, is_v2_exit=True)
    target = env.options.get("compilerinfra", {})
    if device == "cpu":
        bound_args = tuple(
            x.detach().cpu().numpy() if hasattr(x, "detach") else x for x in args
        )
        entry = "prepared_native_sequence"
    else:
        import torch

        if device.startswith("mlu:"):
            import torch_mlu  # noqa: F401
        bound_args = tuple(
            torch.from_numpy(x).to(device)
            if isinstance(x, np.ndarray)
            else (x.to(device) if hasattr(x, "to") else x)
            for x in args
        )
        entry = "prepared_launch"
    return bind_definition(
        definition,
        backend,
        bound_args,
        env,
        device,
        extra_metadata={"candidate": target.get("candidate"), "operator_entry": entry},
    )


def registrations(resolve_definition):
    """Register intent-v2:<exit> implementations dynamically for every declared product exit."""

    def _prepare_exit(backend, case, inputs, env):
        return prepare(resolve_definition(inputs), inputs, env, backend=backend)

    return {
        "intent-v2:" + backend: Implementation(
            "intent-v2:" + backend, partial(_prepare_exit, backend)
        )
        for backend in v2_exit_names()
    }
