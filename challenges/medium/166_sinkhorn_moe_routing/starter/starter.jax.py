import jax
import jax.numpy as jnp


# logits is a tensor on device
@jax.jit
def solve(logits: jax.Array, T: int, E: int, n_iters: int) -> jax.Array:
    # return output tensor directly
    pass
