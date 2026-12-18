import jax
import jax.numpy as jnp


# scores, bias are tensors on device
@jax.jit
def solve(
    scores: jax.Array,
    bias: jax.Array,
    T: int,
    E: int,
    n_group: int,
    topk_group: int,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
