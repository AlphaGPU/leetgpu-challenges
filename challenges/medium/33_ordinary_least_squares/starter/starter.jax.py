# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# X, y are tensors on device
@jax.jit
def solve(X: jax.Array, y: jax.Array, n_samples: int, n_features: int) -> jax.Array:
    # return output tensor directly
    pass
