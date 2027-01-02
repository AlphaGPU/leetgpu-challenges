# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# Q, K, V, alpha, beta are tensors on device
@jax.jit
def solve(
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    batch: int,
    seq_len: int,
    d: int,
) -> jax.Array:
    # return output tensor directly
    pass
