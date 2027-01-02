# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# input, kernel are tensors on device
@jax.jit
def solve(
    input: jax.Array,
    kernel: jax.Array,
    input_rows: int,
    input_cols: int,
    kernel_rows: int,
    kernel_cols: int,
) -> jax.Array:
    # return output tensor directly
    pass
