# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# advantages, log_pi, log_pi_old are tensors on device
@jax.jit
def solve(
    advantages: jax.Array,
    log_pi: jax.Array,
    log_pi_old: jax.Array,
    clip_eps: float,
    B: int,
    S: int,
) -> jax.Array:
    # return output tensor directly
    pass
