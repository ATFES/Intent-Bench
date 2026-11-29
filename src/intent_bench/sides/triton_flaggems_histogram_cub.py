from intent_bench.implementations.cub import histogram
from intent_bench.implementations.prepared import checked_call


def prepare(context):
    samples, = context.inputs
    call = histogram(samples, context.environment)
    return checked_call(call, None, owners={"call_buffers": call.owners})
