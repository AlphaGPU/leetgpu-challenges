# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# x, weight, bias are tensors on device
@jax.jit
def solve(
    x: jax.Array, weight: jax.Array, bias: jax.Array, B: int, L: int, D: int, K: int
) -> jax.Array:
    # return output tensor directly
    pass
