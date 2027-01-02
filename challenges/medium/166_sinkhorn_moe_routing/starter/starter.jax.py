# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# logits is a tensor on device
@jax.jit
def solve(logits: jax.Array, T: int, E: int, n_iters: int) -> jax.Array:
    # return output tensor directly
    pass
