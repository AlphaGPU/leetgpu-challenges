# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# G, Buf are tensors on device
@jax.jit
def solve(G: jax.Array, Buf: jax.Array, M: int, N: int, momentum: float) -> jax.Array:
    # return output tensor directly
    pass
