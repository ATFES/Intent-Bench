from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent.examples.kernels.indexing.relations import roll_rows_forward
from intent_bench.corpus._common.measurement import compile_single
from intent_bench.model import PreparedCall

def prepare(context):
    x = torch.randn((8192, 4096), device='cuda', dtype=torch.float16)
    (_, generated_flat) = compile_single(context, roll_rows_forward, (x.view(-1),), constexprs={'ROW_WIDTH': x.shape[1]})
    generated = PreparedCall(generated_flat.launch, lambda : generated_flat.result().view_as(x))
    return checked_call(generated, None, cuda_graph=True, owners=locals())
