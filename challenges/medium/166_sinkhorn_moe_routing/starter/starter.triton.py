import torch
import triton
import triton.language as tl


# logits, output are tensors on the GPU
def solve(logits: torch.Tensor, output: torch.Tensor, T: int, E: int, n_iters: int):
    pass
