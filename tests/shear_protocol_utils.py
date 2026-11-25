"""Shared check: an oscillatory shear protocol through Lees-Edwards flips.

`run_oscillatory(which)` drives one shear integrator with
gamma_xy(t) = 0.7 sin(2 pi t / 0.4) at dt = 1e-3 through one period, so the
box flips +1, 0, -1, 0 (steps 51, 150, 251, 350), and returns what the tests
assert on. Imported by tests in separate pytest groups (rpy_*, sd_*, other),
so it must not touch the x64 setting.
"""

import numpy as np
import jax
import jax.numpy as jnp

from jax_md import energy, simulate, space

L, DT, PERIOD, G0 = 12.0, 1e-3, 0.4, 0.7
W = 2 * np.pi / PERIOD
STEPS = 360
EXPECTED_FLIPS = [(51, 1), (150, 0), (251, -1), (350, 0)]


def gamma(t):
  return G0 * np.sin(W * t)


def run_oscillatory(which):
  proto = lambda t: (G0 * jnp.sin(W * t), 0.0 * t, 0.0 * t)
  disp, shift, box_of = space.shearing(L * jnp.eye(3), remap=True)
  g = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3)
  jitter = 0.2 * np.random.default_rng(0).uniform(-1, 1, g.shape)
  R0 = jnp.asarray((g + 0.5 + jitter) / 3, dtype=jnp.zeros(()).dtype)
  e = energy.soft_sphere_pair(disp, sigma=2.0, epsilon=10.0)
  eta = 1 / (6 * np.pi)
  jit_apply = True
  if which == 'rpy':
    init, apply = simulate.rpy_with_shear(
        (disp, shift, box_of), e, DT, 1.0, a=1.0, eta=eta,
        shear_vector_schedule=proto, xi=0.5, rcut=4.0, P=6, Mgrid=16)
    pos = lambda s: s.integrator_position
    ok = lambda s: ~(s.rpy_state.real.neighbors.did_buffer_overflow
                     | s.rpy_state.real.neighbors.cell_size_too_small)
  elif which == 'constrained':
    init, apply = simulate.constrained_rpy_with_shear(
        (disp, shift, box_of), e, DT, 1.0, a=1.0, eta=eta,
        shear_vector_schedule=proto, tol=1e-3, n_particles=27, mr_iters=20)
    pos = lambda s: s.brownian_state.positions
    ok = lambda s: ~s.brownian_state.rpy_state.real.neighbors.did_buffer_overflow
  elif which == 'sd':
    init, apply = simulate.sd_with_shear(
        (disp, shift, box_of), e, DT, 1.0, a=1.0, eta=eta,
        shear_vector_schedule=proto, tol=1e-3, n_particles=27,
        capacity_multiplier=3.0)
    pos = lambda s: s.positions
    ok = lambda s: ~s.diagnostics['halted']
    jit_apply = False      # the SD apply_fn is jitted inside; see CLAUDE.md
  elif which == 'hard_sphere':
    init, apply = simulate.brownian_hard_sphere(
        lambda R, **kw: jnp.zeros(()), disp, shift, DT, 1.0, diameter=2.0,
        mobility=1.0, shear_schedule=lambda t: G0 * jnp.sin(W * t),
        box_fn=box_of)
    pos = lambda s: s.position
    ok = lambda s: ~s.reached_max_collision_loops
  else:
    raise ValueError(which)
  if jit_apply:
    apply = jax.jit(apply)

  st = init(jax.random.PRNGKey(5), R0)
  H = np.asarray(simulate.shear_box(box_of, st), np.float64)
  r_prev = np.asarray(pos(st), np.float64) @ H.T
  out = dict(flips=[], max_nonaffine=0.0, errors=0, max_tilt_error=0.0,
             max_omega_rel_error=0.0)
  prev = int(st.shear_flip[0])
  for k in range(STEPS):
    st = apply(st)
    H = np.asarray(simulate.shear_box(box_of, st), np.float64)
    r = np.asarray(pos(st), np.float64) @ H.T
    g1, g0 = gamma((k + 1) * DT), gamma(k * DT)
    d = r - r_prev
    d[:, 0] -= (g1 - g0) * r_prev[:, 1]                # affine part
    s = np.linalg.solve(H, d.T).T
    s -= np.round(s)
    out['max_nonaffine'] = max(out['max_nonaffine'], float(np.abs(s @ H.T).max()))
    r_prev = r
    out['errors'] += int(not bool(ok(st)))
    f = int(st.shear_flip[0])
    if f != prev:
      out['flips'].append((k + 1, f))
      prev = f
    out['max_tilt_error'] = max(out['max_tilt_error'],
                                abs(f + float(st.shear_tilt[0]) - g1))
    if which == 'sd':
      rate = G0 * W * np.cos(W * (k + 1) * DT)
      out['max_omega_rel_error'] = max(
          out['max_omega_rel_error'],
          abs(float(st.omega_inf[2]) + 0.5 * rate) / (0.5 * G0 * W))
  return out
