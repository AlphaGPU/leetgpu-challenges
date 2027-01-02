# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# rewards, values are tensors on device
@jax.jit
def solve(
    rewards: jax.Array,
    values: jax.Array,
    gamma: float,
    lam: float,
    B: int,
    S: int,
) -> jax.Array:
    # return output tensor directly
    pass
