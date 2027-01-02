# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# Q, K_idx, qjl_signs, gamma, Pi, S_mat, codebook are tensors on device
@jax.jit
def solve(
    Q: jax.Array,
    K_idx: jax.Array,
    qjl_signs: jax.Array,
    gamma: jax.Array,
    Pi: jax.Array,
    S_mat: jax.Array,
    codebook: jax.Array,
    B: int,
    S: int,
    D: int,
    C: int,
) -> jax.Array:
    # return output tensor directly
    pass
