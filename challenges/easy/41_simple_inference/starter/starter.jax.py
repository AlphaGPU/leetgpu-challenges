# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# input and model are on device
def solve(input: jax.Array, model) -> jax.Array:
    # return output tensor directly
    pass
