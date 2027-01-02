# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# boxes, scores are tensors on device
@jax.jit
def solve(boxes: jax.Array, scores: jax.Array, N: int, iou_threshold: float) -> jax.Array:
    # return output tensor directly
    pass
