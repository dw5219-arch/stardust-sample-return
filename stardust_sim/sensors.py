"""sensor math: what the switches and the logger see"""

import jax
import jax.numpy as jnp


def axial_decel(a, g, nose, omega, alpha, r):
    """deceleration felt along the nose (m/s^2), + when slowing down

    a, g: cg accel and gravity; omega, alpha: body rate and angular accel;
    r: sensor offset from the cg. all world axes
    """
    f = a - g + jnp.cross(alpha, r) + jnp.cross(omega, jnp.cross(omega, r))
    return -(nose @ f)  # drag pushes against the nose


def port_lag(p_port, p_true, dt, tau):
    """one step of the air catching up through the port"""
    if tau <= 0:
        return p_true
    return p_port + (1 - jnp.exp(-dt / tau)) * (p_true - p_port)


def read(value, bias, sigma, key, lo, hi):
    """one sample: bias + noise, clipped to the range"""
    noisy = value + bias + sigma * jax.random.normal(key, jnp.shape(value))
    return jnp.clip(noisy, lo, hi)


def debounce(is_open, count, valid):
    """reads in a row with the switch open; bad reads don't count either way"""
    return jnp.where(valid, jnp.where(is_open, count + 1, 0), count)


def due(tick, rate_hz, sim_hz):
    """is this tick a sample tick at rate_hz"""
    return tick % round(sim_hz / rate_hz) == 0
