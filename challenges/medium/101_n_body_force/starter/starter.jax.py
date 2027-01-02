# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# positions, masses are tensors on GPU
@jax.jit
def solve(positions: jax.Array, masses: jax.Array, N: int) -> jax.Array:
    # return output tensor directly
    pass
