# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# x, weights are tensors on device
@jax.jit
def solve(
    x: jax.Array,
    weights: jax.Array,
    seq_len: int,
    max_loops: int,
    threshold: float,
) -> jax.Array:
    # return output tensor directly
    pass
