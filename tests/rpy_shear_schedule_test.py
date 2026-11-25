"""rpy_with_shear (and constrained) under steady and oscillatory shear.

Kept apart from shear_schedule_test.py because, like the other rpy_* tests,
it must run in a pytest invocation whose x64 setting does not change during
collection (see CLAUDE.md); it works with x64 on or off.
"""

from absl.testing import absltest
from absl.testing import parameterized

import jax
import jax.numpy as jnp
import numpy as np

from jax_md import dataclasses, energy, simulate, space, test_util
from jax_md.hydro import rpy as hydro_rpy

import shear_protocol_utils

jax.config.parse_flags_with_absl()

FLOAT = jnp.zeros(()).dtype      # float32, or float64 under x64


def _bits(x):
  x = np.asarray(x)
  return x.view(np.uint64 if x.dtype == np.float64 else np.uint32)


def _max_nonaffine(real0, real, boxes, rate, dt):
  """Largest per-step particle displacement minus the affine part (min image)."""
  r = np.concatenate([real0[None], real], 0).astype(np.float64)
  out = 0.0
  for k in range(len(real)):
    H = boxes[k].astype(np.float64)
    ds = np.linalg.solve(H, (r[k + 1] - r[k]).T).T
    ds -= np.round(ds)
    d = ds @ H.T
    d[:, 0] -= rate * dt * r[k, :, 1]
    out = max(out, float(np.max(np.linalg.norm(d, axis=1))))
  return out


class RPYIntegerShearTest(test_util.JAXMDTestCase):

  def test_rpy_with_shear_through_flips(self):
    """rpy_with_shear, Pe = 50, dt = 1e-4: four flips (ties at steps 100,
    300, 500, 700) with no jump and no neighbour-list error."""
    rate, dt, steps, L = 50, 1e-4, 720, 12.0
    sched = space.integer_shear_schedule(rate, dt)
    disp, shift, box_of = space.shearing(L * jnp.eye(3, dtype=FLOAT),
                                         remap=True)
    est = hydro_rpy.estimate_rpy_params(
        1e-3, L * jnp.eye(3), 1.0, 27, 27 * 4.19 / L**3,
        shear_vector_schedule=sched.as_shear_vector_schedule(), shear_remap=True)
    init, apply = simulate.rpy_with_shear(
        (disp, shift, box_of), energy.soft_sphere_pair(disp, sigma=2.0, epsilon=10.0),
        dt, 1.0, a=1.0, eta=1 / (6 * np.pi), shear_vector_schedule=sched,
        **est.as_builder_kwargs())
    g = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3)
    jitter = 0.2 * np.random.default_rng(0).uniform(-1, 1, g.shape)
    R0 = jnp.asarray((g + 0.5 + jitter) / 3, dtype=FLOAT)
    st = init(jax.random.PRNGKey(2), R0)

    def one(st, _):
      st = apply(st)
      nb = st.rpy_state.real.neighbors
      ok = ~(nb.did_buffer_overflow | nb.cell_size_too_small | nb.malformed_box)
      return st, (st.real_position, simulate.shear_box(box_of, st), ok)
    st, (real, boxes, ok) = jax.jit(
        lambda s: jax.lax.scan(one, s, None, length=steps))(st)
    self.assertTrue(bool(np.all(np.asarray(ok))))
    real0 = np.asarray(space.transform(box_of(**sched.shear_kwargs(0)), R0))
    na = _max_nonaffine(real0, np.asarray(real), np.asarray(boxes), rate, dt)
    self.assertLess(na, 0.5)
    self.assertEqual(int(sched(st.step)[0]), 4)
    self.assertEqual(int(st.shear_flip[0]), 4)

    # Restart: an integrator built on schedule.restart(k0), given the state at
    # global step k0 with its local counter reset, continues bitwise. (A fresh
    # init_fn re-allocates the real-space neighbour list, which changes the
    # float32 summation order; that is not a schedule property.)
    k0, more = 650, 60                          # flip (tie) at global step 700
    st_mid = init(jax.random.PRNGKey(2), R0)
    st_mid = jax.jit(lambda s: jax.lax.scan(
        lambda c, _: (apply(c), None), s, None, length=k0))(st_mid)[0]
    ref = jax.jit(lambda s: jax.lax.scan(
        lambda c, _: (apply(c), None), s, None, length=more))(st_mid)[0]
    _, apply_b = simulate.rpy_with_shear(
        (disp, shift, box_of), energy.soft_sphere_pair(disp, sigma=2.0, epsilon=10.0),
        dt, 1.0, a=1.0, eta=1 / (6 * np.pi), shear_vector_schedule=sched.restart(k0),
        t0=k0 * dt, **est.as_builder_kwargs())
    st_b = dataclasses.replace(st_mid, step=jnp.int32(0))
    st_b = jax.jit(lambda s: jax.lax.scan(
        lambda c, _: (apply_b(c), None), s, None, length=more))(st_b)[0]
    np.testing.assert_array_equal(_bits(st_b.integrator_position),
                                  _bits(ref.integrator_position))



  @parameterized.named_parameters(('_rpy', 'rpy'), ('_constrained', 'constrained'))
  def test_oscillatory_protocol_through_flips(self, which):
    """gamma = 0.7 sin(w t): flips +1, 0, -1, 0 at the expected steps, the
    stored flip count and tilt follow gamma(t), and nothing jumps."""
    out = shear_protocol_utils.run_oscillatory(which)
    self.assertEqual(out['flips'], shear_protocol_utils.EXPECTED_FLIPS)
    self.assertEqual(out['errors'], 0)
    self.assertLess(out['max_tilt_error'], 2e-5)
    self.assertLess(out['max_nonaffine'], 0.3)       # Brownian steps ~0.05


if __name__ == '__main__':
  absltest.main()
