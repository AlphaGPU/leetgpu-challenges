# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# x, W_gate, W_up, W_down are tensors on device
@jax.jit
def solve(
    x: jax.Array,
    W_gate: jax.Array,
    W_up: jax.Array,
    W_down: jax.Array,
    M: int,
    d_model: int,
    d_ffn: int,
) -> jax.Array:
    # return output tensor directly
    pass
