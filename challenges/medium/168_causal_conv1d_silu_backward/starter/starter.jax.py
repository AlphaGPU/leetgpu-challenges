import jax
import jax.numpy as jnp


# x, weight, bias, dy are tensors on device
@jax.jit
def solve(
    x: jax.Array, weight: jax.Array, bias: jax.Array, dy: jax.Array, B: int, L: int, D: int, K: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    # return output tensor directly
    pass
