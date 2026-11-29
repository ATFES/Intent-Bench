from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent_bench.corpus._common.loading import load_module
from intent_bench.model import PreparedCall

def prepare(context):
    x = torch.randn((8192, 4096), dtype=torch.bfloat16)
    runtime = load_module(context.project_root / 'corpus/cpu/baselines/pytorch/cpu_runtime.py', 'intent_cpu_reference')

    def side(function):
        scales = torch.zeros((8192, 32), dtype=torch.float32)
        state = {}

        def launch():
            state['outputs'] = function(x, scales)
        return PreparedCall(launch, lambda : state['outputs'], reset=lambda : scales.zero_())
    return checked_call(side(runtime.fp8_groupwise_quantize), (None, None), cuda_graph=False, device_type='cpu', note='既有8192x4096 bf16、group128、E4M3FN量化；原输出及scale容差；独立scale存储，单NUMA8核，PyTorch CPU reference，完整host调用。', owners=locals())
