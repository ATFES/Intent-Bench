"""A user workload: two-step mutable normalization versus an independent oracle."""
import numpy as np
from compilerinfra_bench import ToleranceOverride
from intent_bench import Case, Workload, callable_implementation


def two_steps(x, state):
    state += x.mean(axis=0)
    x -= state
    return x, state


def reference(case, inputs):
    x,state=inputs
    updated=state+x.mean(axis=0)
    return x-updated,updated


bench=Workload(
    "mutable_normalize",[Case("small",{"rows":16,"columns":32}),Case("wide",{"rows":32,"columns":1024})],
    inputs=lambda case,seed:(np.random.default_rng(seed).normal(size=(case.parameters["rows"],case.parameters["columns"])).astype("float32"),
                             np.zeros(case.parameters["columns"],dtype="float32")),
    implementations={"mine":callable_implementation("mine",two_steps,mutable=True)},
    oracle=reference,family="stateful",
    tolerance=ToleranceOverride(atol=1e-5, rtol=1.3e-6, reason="Custom stateful two-step normalization example bound"))
