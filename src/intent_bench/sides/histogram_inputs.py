"""The original floating-key catalog case, captured once for all consumers."""
from .norm_inputs import Arguments

def samples():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    values=torch.randint(0,256,(8*1024*1024,),device=dev,dtype=torch.int32)
    return Arguments((values.to(torch.float32),))
