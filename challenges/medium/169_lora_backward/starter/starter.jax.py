import jax
import jax.numpy as jnp


# x, A, B, dy, dx are tensors on device
@jax.jit
def solve(
    x: jax.Array,
    A: jax.Array,
    B: jax.Array,
    dy: jax.Array,
    dx: jax.Array,
    num_tokens: int,
    d_in: int,
    d_out: int,
    rank: int,
    lora_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    # return output tensor directly
    pass
