from intent.examples.kernels.streaming.attention_f32 import causal_linear_attention_f32
from intent_bench.implementations.prepared import checked_call
from intent_bench.implementations.bangc import prepare_program


def prepare(context):
    program = context.compile(causal_linear_attention_f32)
    return checked_call(prepare_program(context, program), None,
                        device_type='mlu', owners={'program': program})
