import cutlass
import cutlass.cute as cute


# scores, bias, topk_weights, topk_ids are tensors on the GPU
@cute.jit
def solve(
    scores: cute.Tensor,
    bias: cute.Tensor,
    topk_weights: cute.Tensor,
    topk_ids: cute.Tensor,
    T: cute.Int32,
    E: cute.Int32,
    n_group: cute.Int32,
    topk_group: cute.Int32,
    top_k: cute.Int32,
    routed_scaling_factor: cute.Float32,
):
    pass
