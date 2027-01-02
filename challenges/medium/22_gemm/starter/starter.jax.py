# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# A, B, C are tensors on device
@jax.jit
def solve(
    A: jax.Array,
    B: jax.Array,
    C: jax.Array,
    M: int,
    N: int,
    K: int,
    alpha: float,
    beta: float,
) -> jax.Array:
    # return output tensor directly
    pass
