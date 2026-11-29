"""MLU operator timing over a product-owned queue and prepared calls."""
from compilerinfra_bench import cnrt_timer
from ..model import PreparedCall
from .outputs import native_result


def prepare_sequence(sequence, outputs, *, environment, reset=None, close=None, owners=None):
    from intent.runtime.bangc import Queue
    queue = Queue(device=int(environment.device.split(':')[1]),
                  neuware=environment.options.get('neuware', '/usr/local/neuware'))
    restore = reset or (lambda: None)
    def release():
        try:
            queue.close()
        finally:
            if close is not None:
                close()
    return PreparedCall(
        sequence.launch,
        lambda: native_result(outputs),
        reset=restore,
        compile=sequence.compile,
        close=release,
        native_measure=lambda settings: cnrt_timer(lambda: sequence.enqueue(queue), queue, settings, reset=restore),
        device=f"mlu:{queue.device}",
        timing="cnrt_notifier",
        owners=(sequence, owners),
        metadata={"execution": "local_jit", "scope_note": "Complete authored sequence; transfers and state restoration excluded"},
    )


def prepare_program(context, program, arguments=None, *, mutable_positions=(), result=None):
    """Stage declared inputs; binding and the complete sequence belong to Intent."""
    import intent
    import numpy as np
    import torch
    environment = context.environment
    buffers = intent.HostBuffers(context.provider, environment.device,
        environment.options.get('intent', {}).get(context.provider, {}))
    arguments = context.inputs if arguments is None else arguments
    native = tuple(buffers.input(value, writable=index in mutable_positions,
                                 preserve=index in mutable_positions)
                   if isinstance(value, (torch.Tensor, np.ndarray)) else value
                   for index, value in enumerate(arguments))
    try:
        call = program.prepare(*native)
        buffers.retain_outputs(call.result())
        output = call.result() if result is None else result(call, native)
    except Exception:
        buffers.close()
        raise
    def close():
        try:
            for kernel in context.kernels:
                kernel.close()
        finally:
            buffers.close()
    prepared = prepare_sequence(call, output, environment=environment, reset=buffers.reset,
                                close=close, owners=(program, buffers))
    prepared.metadata['compiler_artifacts'] = context.artifacts
    prepared.compiler_observations = lambda: [artifact.observation for kernel in context.kernels
                                             for artifact in kernel.artifacts if artifact.observation is not None]
    return prepared
