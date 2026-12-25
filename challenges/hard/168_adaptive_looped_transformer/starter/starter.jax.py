import jax
import jax.numpy as jnp


# x, weights are tensors on device
@jax.jit
def solve(
    x: jax.Array,
    weights: jax.Array,
    seq_len: int,
    max_loops: int,
    threshold: float,
) -> jax.Array:
    # return output tensor directly
    pass
