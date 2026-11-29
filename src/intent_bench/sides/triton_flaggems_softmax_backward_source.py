from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent_bench.references.torch_ops import softmax_backward
from intent_bench.corpus._common.measurement import functional_launch

def prepare(context):
    probabilities = torch.randn((4096, 4097), device='cuda', dtype=torch.float32)
    gradient = torch.randn_like(probabilities)
    source = functional_launch(lambda : softmax_backward(*(probabilities, gradient)))
    return checked_call(source, None, cuda_graph=True, owners=locals())
