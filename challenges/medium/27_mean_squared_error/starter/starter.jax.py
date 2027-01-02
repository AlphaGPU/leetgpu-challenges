# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# predictions, targets are tensors on device
@jax.jit
def solve(predictions: jax.Array, targets: jax.Array, N: int) -> jax.Array:
    # return output tensor directly
    pass
