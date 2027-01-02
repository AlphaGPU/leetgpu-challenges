# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu

import jax
import jax.numpy as jnp


# params, grad, m, v, offsets are tensors on device
@jax.jit
def solve(
    params: jax.Array,
    grad: jax.Array,
    m: jax.Array,
    v: jax.Array,
    offsets: jax.Array,
    N: int,
    T: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    t: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    # return output tensor directly
    pass
