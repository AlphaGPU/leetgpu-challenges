# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# signal is a tensor on device
@jax.jit
def solve(signal: jax.Array, M: int, N: int) -> jax.Array:
    # return output tensor directly
    pass
