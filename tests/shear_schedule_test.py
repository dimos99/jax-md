"""Tests for the exact, step-indexed Lees-Edwards schedule.

`space.integer_shear_schedule` computes the flip count m_k = floor(k p/q + 1/2)
and the reduced tilt r_k of global step k from integers, so that every consumer
(integrator remap, box, a driver's neighbour list) takes the same flip decision.
These tests pin it against exact rational arithmetic, check that it does not
depend on the compiled context, and run the shear integrators through several
flips with it.
"""

from fractions import Fraction

from absl.testing import absltest
from absl.testing import parameterized

import jax
import jax.numpy as jnp
import numpy as np

from jax_md import dataclasses, energy, simulate, space, test_util

jax.config.parse_flags_with_absl()

# (rate, dt) pairs of start-up shear runs; only the last one is dyadic.
CASES = [(0.25, 1e-4), (0.5, 1e-4), (1, 1e-4), (5, 1e-4), (10, 1e-4),
         (50, 1e-4), (0.25, 5e-4), (50, 5e-4), (1, 2.0**-17)]
GAMMA_MAX = 100
TIE_TILT = np.nextafter(np.float32(-0.5), np.float32(0.0))


def _bits(x):
  return np.asarray(x, dtype=np.float32).view(np.uint32)


def _named(cases):
  return [dict(testcase_name=f'_rate{r:g}_dt{d:g}', rate=r, dt=d)
          for r, d in cases]


class IntegerShearScheduleTest(test_util.JAXMDTestCase):

  @parameterized.named_parameters(_named(CASES))
  def test_matches_exact_arithmetic(self, rate, dt):
    """m_k exact and r_k within one float32 ulp, for every k up to gamma = 100."""
    s = space.integer_shear_schedule(rate, dt)
    p, q = s.p, s.q
    self.assertEqual(Fraction(p, q), Fraction(repr(float(rate))) * Fraction(repr(dt)))
    k_end = -(-GAMMA_MAX * q // p)
    ks = np.arange(k_end + 1, dtype=np.int64)
    m, r = s(jnp.asarray(ks, dtype=jnp.int32))
    m = np.asarray(m).astype(np.int64)
    r = np.asarray(r)

    m_ref = (2 * p * ks + q) // (2 * q)      # floor(k p/q + 1/2), exact in int64
    np.testing.assert_array_equal(m, m_ref)
    # Fraction check on every flip neighbourhood and on random steps.
    flips = np.nonzero(np.diff(m_ref))[0]
    sub = np.unique(np.clip(np.r_[(flips[:, None] + np.arange(-1, 3)).ravel(),
                                  np.random.default_rng(0).integers(0, k_end, 2000)],
                            0, k_end))
    for k in sub.tolist():
      self.assertEqual(int(m[k]), (Fraction(p * k, q) + Fraction(1, 2)).__floor__())

    n_ref = p * ks - q * m_ref
    ulp = np.spacing(np.abs(r)).astype(np.float64)
    np.testing.assert_array_less(np.abs(r.astype(np.float64) - n_ref / q), ulp * (1 + 1e-12))
    self.assertTrue(np.all((r > -0.5) & (r < 0.5)))
    # Ties gamma = j + 1/2: the flip happens there and the tilt is just above -1/2.
    ties = np.nonzero(2 * n_ref == -q)[0]
    self.assertGreater(len(ties), 0)
    np.testing.assert_array_equal(m_ref[ties] - m_ref[ties - 1], 1)
    np.testing.assert_array_equal(_bits(r[ties]), _bits(TIE_TILT))

    # Restart identity: schedule(step0=k0) at j == schedule at k0 + j.
    for k0 in (1, int(ties[0]), k_end // 3):
      mr, rr = s.restart(k0)(jnp.arange(k_end + 1 - k0, dtype=jnp.int32))
      np.testing.assert_array_equal(np.asarray(mr), m[k0:])
      np.testing.assert_array_equal(_bits(rr), _bits(r[k0:]))

  @parameterized.named_parameters(_named([(5, 1e-4), (0.25, 5e-4), (50, 1e-4)]))
  def test_code_path_independence(self, rate, dt):
    """Eager, jit, fori_loop (fused with other arithmetic) and scalar calls
    give bitwise identical m and r."""
    s = space.integer_shear_schedule(rate, dt)
    n = 4 * (s.q // s.p) + 3
    ks = jnp.arange(n, dtype=jnp.int32)
    m_e, r_e = s(ks)
    m_j, r_j = jax.jit(s)(ks)

    def body(k, c):
      m_acc, r_acc, x = c
      m, r = s(k)
      x = x * jnp.float32(0.999) + r * jnp.float32(3.0) + m.astype(jnp.float32)
      return m_acc.at[k].set(m), r_acc.at[k].set(r), x
    m_l, r_l, _ = jax.jit(lambda: jax.lax.fori_loop(
        0, n, body, (jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.float32),
                     jnp.float32(0.0))))()
    for m_x, r_x in ((m_j, r_j), (m_l, r_l)):
      np.testing.assert_array_equal(np.asarray(m_x), np.asarray(m_e))
      np.testing.assert_array_equal(_bits(r_x), _bits(r_e))
    for k in range(0, n, max(1, n // 50)):
      m_k, r_k = s(k)
      self.assertEqual(int(m_k), int(m_e[k]))
      self.assertEqual(_bits(r_k), _bits(r_e[k]))

  def test_validation(self):
    with self.assertRaisesRegex(ValueError, 'denominator'):
      space.integer_shear_schedule(np.float32(0.3), 1e-4)
    with self.assertRaisesRegex(ValueError, 'int32'):
      space.integer_shear_schedule(50, 5e-4, max_step=2**30)
    s = space.integer_shear_schedule('0.25', '1e-4', max_step=10**7)
    self.assertEqual((s.p, s.q), (1, 40000))
    self.assertTrue(np.isnan(float(s(s.max_step + 1)[1])))
    disp, shift, box_of = space.shearing(10.0 * jnp.eye(3), remap=True)
    zero = lambda R, **kw: jnp.zeros((), R.dtype)
    with self.assertRaisesRegex(ValueError, 'dt'):
      simulate.brownian_with_shear(zero, shift, 2e-4, 1.0, 1.0, strain_schedule=s)
    with self.assertRaisesRegex(ValueError, 'remap'):
      simulate.brownian_with_shear(zero, shift, 1e-4, 1.0, 1.0, strain_schedule=s,
                                   remap=False)
    with self.assertRaisesRegex(ValueError, 'not both'):
      simulate.brownian_with_shear(zero, shift, 1e-4, 1.0, 1.0, strain_schedule=s,
                                   shear_schedule=lambda t: t)

  def test_exact_velocity_gradient(self):
    """SD's ambient gradient is the exact rate, not a float32 difference."""
    rate = 0.25
    box = jnp.array([[20.0, -9.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
                    dtype=jnp.float32)
    L = np.asarray(simulate._schedule_velocity_gradient(box, rate, 3))
    expected = np.zeros((3, 3), np.float32)
    expected[0, 1] = rate
    np.testing.assert_array_equal(L, expected)
    # Tilted base box (yz): L = Hdot H^-1 with Hdot[0, 1] = rate H[1, 1].
    box = box.at[1, 2].set(4.0)
    H = np.asarray(box, np.float64)
    Hdot = np.zeros((3, 3)); Hdot[0, 1] = rate * H[1, 1]
    np.testing.assert_allclose(
        np.asarray(simulate._schedule_velocity_gradient(box, rate, 3)),
        Hdot @ np.linalg.inv(H), rtol=1e-6, atol=1e-7)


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


def _lattice(n_side, L):
  g = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing='ij'), -1)
  g = g.reshape(-1, 3)
  jitter = 0.2 * np.random.default_rng(0).uniform(-1, 1, g.shape)
  return jnp.asarray((g + 0.5 + jitter) / n_side, dtype=jnp.float32)


class IntegerShearIntegratorTest(test_util.JAXMDTestCase):

  def _brownian(self, sched, L=10.0):
    disp, shift, box_of = space.shearing(L * jnp.eye(3, dtype=jnp.float32),
                                         remap=True)
    e = energy.soft_sphere_pair(disp, sigma=2.0, epsilon=10.0)
    init, apply = simulate.brownian_with_shear(
        e, shift, float(sched.dt), 1.0, 1.0, strain_schedule=sched)
    return init, jax.jit(apply), box_of

  def test_brownian_through_flips(self):
    """Pe = 5, dt = 1e-3: flips at steps 100, 300, 500 (exact ties); the
    trajectory stays continuous and the driver-side remap matches."""
    rate, dt, steps = 5, 1e-3, 600
    sched = space.integer_shear_schedule(rate, dt)
    init, apply, box_of = self._brownian(sched)
    R0 = _lattice(3, 10.0)
    st = init(jax.random.PRNGKey(0), R0)
    real0 = np.asarray(space.transform(box_of(**sched.shear_kwargs(0)), R0))
    reals, boxes = [], []
    for _ in range(steps):
      predicted = sched.remap(st.position, st.step)
      st = apply(st)
      # The integrator remaps exactly as the driver predicts: positions move
      # by a Brownian step from the predicted ones, never by a box flip.
      dpos = np.asarray(st.position) - np.asarray(predicted)
      self.assertLess(np.max(np.abs(dpos - np.round(dpos))), 0.05)
      box = box_of(**sched.shear_kwargs(st.step))
      boxes.append(np.asarray(box))
      reals.append(np.asarray(space.transform(box, st.position)))
    self.assertEqual(int(st.step), steps)
    self.assertEqual(int(sched(st.step)[0]), 3)
    na = _max_nonaffine(real0, np.stack(reals), boxes, rate, dt)
    self.assertLess(na, 0.5)

  def test_brownian_restart_bitwise(self):
    """N + checkpoint (positions, key, global step) + N == 2N steps."""
    sched = space.integer_shear_schedule(50, 1e-3)
    init, apply, _ = self._brownian(sched)
    R0 = _lattice(3, 10.0)
    full = init(jax.random.PRNGKey(1), R0)
    for _ in range(40):
      full = apply(full)
    half = init(jax.random.PRNGKey(1), R0)
    for _ in range(10):
      half = apply(half)
    k0 = sched.global_step(half.step)          # global step 10: an exact tie
    sched_b = sched.restart(k0)
    init_b, apply_b, _ = self._brownian(sched_b)
    st = init_b(half.rng, half.position)
    for _ in range(30):
      st = apply_b(st)
    np.testing.assert_array_equal(_bits(st.position), _bits(full.position))


if __name__ == '__main__':
  absltest.main()
