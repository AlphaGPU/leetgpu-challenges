# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# a, x are tensors on device
@jax.jit
def solve(a: jax.Array, x: jax.Array, B: int, L: int) -> jax.Array:
    # return output tensor directly
    pass
