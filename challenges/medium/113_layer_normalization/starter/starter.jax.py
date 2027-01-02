# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# input, weight, bias are tensors on device
@jax.jit
def solve(
    input: jax.Array, weight: jax.Array, bias: jax.Array, N: int, C: int, eps: float
) -> jax.Array:
    # return output tensor directly
    pass
