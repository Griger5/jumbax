import jax
import jax.numpy as jnp

@jax.jit
def cosine(x):
    return jnp.cos(x)