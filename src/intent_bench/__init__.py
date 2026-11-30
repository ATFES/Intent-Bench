"""Public benchmark API; importing it requires neither Intent nor a device SDK."""

from .model import (Case, Environment, Implementation, Measurement, PreparedCall,
                    Workload, BenchError, ExpressionGap, EnvironmentUnavailable)
from .api import callable_implementation
from .environments import load_environment
from .loading import load_workload
from .request import RunRequest
from .service import run, RunOutcome

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("intentdsl-bench")
except Exception:
    __version__ = "0.3.0"

__all__ = ["Case", "Environment", "Implementation", "Measurement", "PreparedCall",
           "Workload", "callable_implementation", "BenchError",
           "ExpressionGap", "EnvironmentUnavailable", "load_environment", "load_workload",
           "RunRequest", "RunOutcome", "run", "__version__"]
