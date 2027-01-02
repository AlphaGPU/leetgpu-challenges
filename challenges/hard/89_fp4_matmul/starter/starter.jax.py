# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# x_q, x_scales, w_q, w_scales are tensors on GPU
@jax.jit
def solve(
    x_q: jax.Array,
    x_scales: jax.Array,
    w_q: jax.Array,
    w_scales: jax.Array,
    alpha: float,
    M: int,
    N: int,
    K: int,
) -> jax.Array:
    # return output tensor directly
    pass
