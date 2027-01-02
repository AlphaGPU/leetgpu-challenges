# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# A, x are tensors on device
@jax.jit
def solve(A: jax.Array, x: jax.Array, M: int, N: int, nnz: int) -> jax.Array:
    # return output tensor directly
    pass
