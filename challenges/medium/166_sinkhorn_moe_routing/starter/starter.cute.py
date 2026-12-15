import cutlass
import cutlass.cute as cute


# logits, output are tensors on the GPU
@cute.jit
def solve(
    logits: cute.Tensor,
    output: cute.Tensor,
    T: cute.Int32,
    E: cute.Int32,
    n_iters: cute.Int32,
):
    pass
