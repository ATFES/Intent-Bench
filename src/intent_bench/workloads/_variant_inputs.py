"""Construct input shapes and floating values for parameterized cases."""
import numpy as np


def row_shape(parameters, columns="columns"):
    batch = parameters.get("batch_shape", (parameters["rows"],))
    return (*batch, parameters[columns])


def numpy_dtype(name):
    if name == "bfloat16":
        import ml_dtypes

        return ml_dtypes.bfloat16
    return np.dtype(name)


def cast_primary(arguments, primary, target):
    """Keep indices, packed records, scalars and wider statistics unchanged."""
    if primary == target:
        return arguments
    from .author_inputs import ProgramInput, _wrap

    typecodes = {"float16": "f16", "float32": "f32", "bfloat16": "bf16", "float64": "f64"}

    def convert(value):
        if isinstance(value, ProgramInput):
            if value.dtype == typecodes.get(primary):
                return _wrap(value.to_numpy().astype(numpy_dtype(target)), typecodes[target])
        elif isinstance(value, np.ndarray):
            if value.dtype.name == primary:
                return value.astype(numpy_dtype(target))
        elif str(getattr(value, "dtype", "")) == "torch." + primary:
            import torch

            return value.to(getattr(torch, target))
        return value

    if isinstance(arguments, dict):
        return {key: convert(value) for key, value in arguments.items()}
    return tuple(map(convert, arguments))
