from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import UnsafePointer
from std.math import ceildiv


# x, weight, bias, dy, dx, dweight, dbias are device pointers
@export
def solve(
    x: UnsafePointer[Float32, MutAnyOrigin],
    weight: UnsafePointer[Float32, MutAnyOrigin],
    bias: UnsafePointer[Float32, MutAnyOrigin],
    dy: UnsafePointer[Float32, MutAnyOrigin],
    dx: UnsafePointer[Float32, MutAnyOrigin],
    dweight: UnsafePointer[Float32, MutAnyOrigin],
    dbias: UnsafePointer[Float32, MutAnyOrigin],
    B: Int32,
    L: Int32,
    D: Int32,
    K: Int32,
) raises:
    pass
