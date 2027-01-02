# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# data_x, data_y, initial_centroid_x, initial_centroid_y are tensors on device
@jax.jit
def solve(
    data_x: jax.Array,
    data_y: jax.Array,
    initial_centroid_x: jax.Array,
    initial_centroid_y: jax.Array,
    sample_size: int,
    k: int,
    max_iterations: int,
) -> jax.Array:
    # return output tensor directly
    pass
