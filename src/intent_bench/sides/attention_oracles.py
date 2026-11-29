"""Numerical judges for the materialized mixed-attention and bucketed norm inputs."""
from intent_bench.corpus.cpu.baselines.pytorch.cpu_runtime import prepare_attention_backward
from intent_bench.model import PreparedCall
from intent_bench.references.aten_rows import (
    bucketed_norm_backward,
    grouped_split_decode,
    paged_split_decode,
)


def grouped(context):
    q, k, v, scale = context.inputs
    result = {}

    def launch():
        result["y"] = grouped_split_decode(q, k, v, scale)

    return PreparedCall(launch, lambda: result["y"], device=str(q.device), tolerance=None)


def paged_mla(context):
    args = context.inputs
    result = {}

    def launch():
        result["y"] = paged_split_decode(*args)

    return PreparedCall(launch, lambda: result["y"], device=str(args[0].device), tolerance=None)


def norm_backward(context):
    args = context.inputs
    result = {}

    def launch():
        result["grads"] = bucketed_norm_backward(*args)

    return PreparedCall(launch, lambda: result["grads"], device=str(args[0].device), tolerance=None)


def backward(context):
    q, k, v, _, dy, _, scale = context.inputs
    _, _, gradients = prepare_attention_backward(q, k, v, dy, scale)
    result = {}

    def launch():
        result["grads"] = gradients()

    return PreparedCall(launch, lambda: result["grads"], device=str(q.device), tolerance=None)
