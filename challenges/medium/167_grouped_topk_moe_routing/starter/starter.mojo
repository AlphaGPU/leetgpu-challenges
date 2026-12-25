from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import UnsafePointer
from std.math import ceildiv


# scores, bias, topk_weights, topk_ids are device pointers
@export
def solve(
    scores: UnsafePointer[Float32, MutAnyOrigin],
    bias: UnsafePointer[Float32, MutAnyOrigin],
    topk_weights: UnsafePointer[Float32, MutAnyOrigin],
    topk_ids: UnsafePointer[Int32, MutAnyOrigin],
    T: Int32,
    E: Int32,
    n_group: Int32,
    topk_group: Int32,
    top_k: Int32,
    routed_scaling_factor: Float32,
) raises:
    pass
