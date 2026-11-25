"""Timebase helpers for shear runs.

The Lees-Edwards flips are not predicted here: drivers take the box of a
state from `simulate.shear_box(box_of, state)` and its flip counts from
`state.shear_flip`, so they can never disagree with the integrator.
"""

import jax.numpy as jnp


def _time_from_step(step, *, dt: float, t0: float, dtype):
  """Returns simulation time `t0 + step * dt` in the requested dtype."""
  step_arr = jnp.asarray(step, dtype=jnp.int32)
  dt_arr = jnp.asarray(dt, dtype=dtype)
  t0_arr = jnp.asarray(t0, dtype=dtype)
  return t0_arr + step_arr.astype(dtype) * dt_arr


def _state_step(state, *, dt: float, t0: float):
  """Returns an integer step, deriving it from time when needed."""
  state_step = getattr(state, 'step', None)
  if state_step is not None:
    return jnp.asarray(state_step, dtype=jnp.int32)
  time_arr = jnp.asarray(state.time)
  dt_arr = jnp.asarray(dt, dtype=time_arr.dtype)
  t0_arr = jnp.asarray(t0, dtype=time_arr.dtype)
  step_float = (time_arr - t0_arr) / dt_arr
  return jnp.asarray(jnp.floor(step_float + 0.5), dtype=jnp.int32)


def _state_time_from_step(state, *, dt: float, t0: float):
  """Returns current simulation time, preferring integer step when present."""
  state_step = getattr(state, 'step', None)
  state_time = getattr(state, 'time', None)
  if state_step is not None:
    if state_time is not None:
      time_dtype = jnp.asarray(state_time).dtype
    else:
      time_dtype = state.integrator_position.dtype
    return _time_from_step(state_step, dt=dt, t0=t0, dtype=time_dtype)
  if state_time is None:
    raise AttributeError('State must provide either step or time.')
  return jnp.asarray(state_time)
