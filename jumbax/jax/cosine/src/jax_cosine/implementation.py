from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

@partial(jax.jit, static_argnames=("n_iters",))
def cosine(x, n_iters=1):
    def body(_, x):
        return jnp.cos(x)
    return lax.fori_loop(0, n_iters, body, x)