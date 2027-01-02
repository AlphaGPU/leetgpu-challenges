# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# src, dst are tensors on GPU
@jax.jit
def solve(src: jax.Array, dst: jax.Array, N: int, M: int) -> jax.Array:
    # return output tensor directly
    pass
