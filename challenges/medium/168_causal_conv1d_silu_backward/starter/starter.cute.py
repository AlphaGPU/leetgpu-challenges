import cutlass
import cutlass.cute as cute


# x, weight, bias, dy, dx, dweight, dbias are tensors on the GPU
@cute.jit
def solve(
    x: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    dy: cute.Tensor,
    dx: cute.Tensor,
    dweight: cute.Tensor,
    dbias: cute.Tensor,
    B: cute.Int32,
    L: cute.Int32,
    D: cute.Int32,
    K: cute.Int32,
):
    pass
