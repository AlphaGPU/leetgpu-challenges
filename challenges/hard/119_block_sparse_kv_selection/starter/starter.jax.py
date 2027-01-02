# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# Q, K, V are tensors on device
@jax.jit
def solve(
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    block_size: int,
    num_selected: int,
) -> jax.Array:
    # return output tensor directly
    pass
