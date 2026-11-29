"""Convert a public V2 prepared call to the Bench operator protocol."""

from .v2_program import bind_definition


def prepare(definition, args, env, backend="triton"):
    target = env.options.get("compilerinfra", {})
    prepared = bind_definition(
        definition,
        backend,
        args,
        env,
        env.device,
        extra_metadata={"candidate": target.get("candidate"), "operator_entry": "prepared_launch"},
    )
    if backend == "cutile":
        orig_result = prepared.result

        def result():
            out = orig_result()
            if "cold_compile" in prepared.metadata:
                # Preserve cuTile deferred compilation stats if updated on first launch.
                pass
            return out

        prepared.result = result
    return prepared
