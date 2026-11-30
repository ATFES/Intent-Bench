from dataclasses import dataclass
from types import SimpleNamespace

from compilerinfra_bench import sample_timer

from .loading import intent_environment, load
from .model import Case, Implementation, PreparedCall, Workload
from .providers import provider_implementations
from .trees import clone, restore


@dataclass
class KernelSymbol:
    reference: str
    member: str

    def resolve(self):
        return getattr(load(self.reference), self.member)


@dataclass
class InputBundle:
    arguments: tuple
    kernel: str
    reference: str
    tolerance: object = None
    constexprs: dict | None = None
    mutable_positions: tuple[int, ...] = ()


def cpu_workload(row, factory):
    def inputs(case, seed):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return factory()

    def oracle(case, data):
        from .references import pytorch_cpu as cpu_runtime

        output = getattr(cpu_runtime, data.reference)(*data.arguments)
        return observed(output, data)

    def observed(output, data):
        return (output, tuple(data.arguments[i] for i in data.mutable_positions)) if data.mutable_positions else output

    def source(case, data, env):
        import torch

        torch.set_num_threads(env.threads)
        if data.reference.endswith(".py"):
            from .source_support import PACKAGE_ROOT as PROJECT_ROOT

            prepare = load(str(PROJECT_ROOT / data.reference) + ":prepare")
            call = prepare(
                SimpleNamespace(workers=env.threads, executable=env.options.get("mojo")),
                *data.arguments,
            )
            metadata = {"reference_source": data.reference}
            return PreparedCall(
                call.launch,
                call.result,
                native_measure=lambda settings: sample_timer(call, settings, lambda: None, metadata=metadata),
                timing="cpu_native_monotonic",
                metadata=metadata,
            )
        from .references import pytorch_cpu as cpu_runtime

        state = {}
        initial = clone(data.arguments)

        def run():
            state["output"] = observed(getattr(cpu_runtime, data.reference)(*data.arguments), data)

        return PreparedCall(
            run,
            lambda: state["output"],
            reset=lambda: restore(data.arguments, initial),
            metadata={"reference_function": data.reference},
            scopes=("prepared_call", "host_call"),
        )

    def generated(case, data, env):
        if row["kernel"] in {"fused_linear_cross_entropy", "paged_gqa_f16_reduction", "histogram"}:
            from .implementations.advanced_intent import prepare

            return prepare(row["kernel"], data.arguments, env)
        intent_environment(env)
        definition = load(data.kernel)
        constexprs = {
            key: value.resolve() if isinstance(value, KernelSymbol) else value
            for key, value in (data.constexprs or {}).items()
        }
        from .implementations.intent import make_kernel

        artifact = make_kernel(definition, env, "mojo", constexprs=constexprs or None)
        call = artifact.prepare(*data.arguments)
        initial = clone(data.arguments)
        host_state = {}
        from .implementations.prepared import intent_sequence

        reset = lambda: restore(data.arguments, initial)

        def host_run():
            host_state["output"] = artifact.run(*data.arguments)

        metadata = {"artifacts": [str(a.cache_directory) for a in artifact.artifacts]}
        prepared = intent_sequence(
            call,
            lambda: observed(call.result(), data),
            reset=reset,
            metadata=metadata,
            host_run=host_run,
            host_result=lambda: observed(host_state["output"], data),
            release=artifact.close,
        )
        prepared.compiler_observations = lambda: tuple(
            a.observation for a in artifact.artifacts if a.observation is not None
        )
        return prepared

    native_source = "/baselines/mojo/" in (row.get("source_runtime") or "")
    reference = Implementation("oracle", source) if native_source else oracle
    source_name = "mojo" if native_source else "torch"
    implementations = {
        source_name: Implementation(source_name, source),
        "intent:mojo": Implementation("intent:mojo", generated),
    }
    from .implementations.v2_program import CATALOG, registrations

    if row["kernel"] in CATALOG:
        implementations.update(registrations(row["kernel"]))
    implementations.update(provider_implementations(row["name"]))
    return Workload(
        row["name"],
        [Case(row["case"], {"profile": "original"})],
        inputs,
        implementations,
        oracle=reference,
        tolerance=lambda case, data: data.tolerance,
        family=row["family"],
        parameter_keys=(),
    )
