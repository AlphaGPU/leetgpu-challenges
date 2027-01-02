# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# X, W, targets are tensors on device
@jax.jit
def solve(X: jax.Array, W: jax.Array, targets: jax.Array, N: int, D: int, V: int) -> jax.Array:
    # return output tensor directly
    pass
