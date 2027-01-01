import cutlass
import cutlass.cute as cute


# x, A, B, dy, dx, dA, dB are tensors on the GPU
@cute.jit
def solve(
    x: cute.Tensor,
    A: cute.Tensor,
    B: cute.Tensor,
    dy: cute.Tensor,
    dx: cute.Tensor,
    dA: cute.Tensor,
    dB: cute.Tensor,
    num_tokens: cute.Int32,
    d_in: cute.Int32,
    d_out: cute.Int32,
    rank: cute.Int32,
    lora_scale: cute.Float32,
):
    pass
