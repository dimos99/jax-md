"""Tests for the Lees-Edwards shear protocols of the shear integrators.

The integrators take a float protocol gamma(t) (any time dependence) or the
exact steady-shear `space.integer_shear_schedule`. The integer schedule
computes the flip count m_k = floor(k p/q + 1/2) and the reduced tilt r_k of
global step k from integers; these tests pin it against exact rational
arithmetic and check that it does not depend on the compiled context. For
both kinds the integrators compute the flip count once per step and carry it
in the state, so a driver that reads the box from the state can never
disagree with them; the integrator tests run through flips with a driver
neighbour list, check the exact strain rate, and restart from checkpoints.
"""

from fractions import Fraction

from absl.testing import absltest
from absl.testing import parameterized

import jax
import jax.numpy as jnp
import numpy as np

from jax_md import dataclasses, energy, partition, simulate, space, test_util

import shear_protocol_utils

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
      simulate.brownian_with_shear(zero, shift, 2e-4, 1.0, 1.0, shear_schedule=s)
    with self.assertRaisesRegex(ValueError, 'remap'):
      simulate.brownian_with_shear(zero, shift, 1e-4, 1.0, 1.0, shear_schedule=s,
                                   remap=False)
    with self.assertRaisesRegex(ValueError, 't0'):
      simulate.brownian_with_shear(zero, shift, 1e-4, 1.0, 1.0,
                                   shear_schedule=s.restart(10), t0=0.5)
    with self.assertRaisesRegex(TypeError, 'removed'):
      space.shearing(10.0 * jnp.eye(3), shear_schedule=lambda t: t)


class ShearProtocolTest(test_util.JAXMDTestCase):

  def _protocol(self, schedule, dt=1e-4, t0=0.0, remap=True):
    return simulate._ShearProtocol(schedule, dt=dt, t0=t0, remap=remap,
                                   dtype=jnp.float32, name='test', vector=True)

  def test_exact_rate_at_long_times(self):
    """The ambient rate is d gamma/dt of the protocol, exact at t ~ 400.

    Negative control: the central difference of the float32 strain that the
    integrators used before is off by more than 10% there.
    """
    rate, dt, k = 0.25, 1e-4, 4_000_000                 # gamma = 100
    lin = self._protocol(lambda t: (rate * t, 0.0 * t, 0.0 * t), dt=dt)
    t = lin.time(k)
    self.assertEqual(float(lin.rates(t)[0]), np.float32(rate))
    f32 = np.float32
    tt = f32(t)
    fd = (f32(rate) * (tt + f32(0.5) * f32(dt)) -
          f32(rate) * (tt - f32(0.5) * f32(dt))) / f32(dt)
    self.assertGreater(abs(fd / rate - 1), 0.1)
    # Oscillatory protocol on all planes: the analytic derivative.
    g0, w = 0.7, 2 * np.pi / 0.26
    osc = self._protocol(lambda t: (g0 * jnp.sin(w * t), 0.5 * g0 * jnp.cos(w * t),
                                    0.0 * t))
    for tk in (0.013, 0.2, 37.0):
      np.testing.assert_allclose(
          np.asarray(osc.rates(jnp.float32(tk))),
          [g0 * w * np.cos(w * tk), -0.5 * g0 * w * np.sin(w * tk), 0.0],
          rtol=2e-5 * max(1.0, w * tk), atol=1e-5)
    # The integer schedule gives the rate itself.
    exact = self._protocol(space.integer_shear_schedule('0.25', '1e-4'))
    self.assertEqual(float(exact.rates(t)[0]), np.float32(rate))

  def test_ambient_velocity_gradient(self):
    """L = dH/dt H^-1, written out for an upper-triangular box."""
    box = jnp.array([[20.0, -9.0, 3.0], [0.0, 20.0, 4.0], [0.0, 0.0, 18.0]],
                    dtype=jnp.float32)
    rates = jnp.array([0.25, -0.1, 0.3], dtype=jnp.float32)
    L = np.asarray(simulate._ambient_velocity_gradient(box, rates, 3))
    H = np.asarray(box, np.float64)
    Hdot = np.zeros((3, 3))
    Hdot[0, 1] = 0.25 * H[1, 1]
    Hdot[0, 2] = -0.1 * H[2, 2]
    Hdot[1, 2] = 0.3 * H[2, 2]
    np.testing.assert_allclose(L, Hdot @ np.linalg.inv(H), rtol=1e-6, atol=1e-7)
    # Steady xy shear in an untilted base box: exactly the rate.
    L = np.asarray(simulate._ambient_velocity_gradient(
        box.at[1, 2].set(0.0), jnp.array([0.25, 0.0, 0.0]), 3))
    expected = np.zeros((3, 3), np.float32)
    expected[0, 1] = 0.25
    np.testing.assert_array_equal(L, expected)

  def test_reduced_tilt_at_half_integers(self):
    """At and next to half-integer strains the tilt stays strictly inside
    (-1/2, 1/2), so no later floor(r + 1/2) sees another flip, and m + r is
    the strain to float32 accuracy. (Which side of j + 1/2 a value within an
    ulp lands on is float rounding; it does not matter, because the
    integrators remap by the change of the stored flip count.)"""
    vals = [0.5, np.nextafter(np.float32(0.5), np.float32(0)), 1.5, -0.5, -1.5,
            2.4999998, 0.0]
    for g in vals:
      g = np.float32(g)
      proto = self._protocol(lambda t, g=g: (g + 0.0 * t, 0.0 * t, 0.0 * t))
      m, r = proto.reduced(0)
      m, r = int(m[0]), float(r[0])
      if abs(abs(float(g)) % 1 - 0.5) > 1e-6:
        self.assertEqual(m, int(np.floor(np.float64(g) + 0.5)))
      self.assertTrue(-0.5 < r < 0.5, (g, r))
      self.assertEqual(np.floor(np.float32(r) + np.float32(0.5)), 0.0)
      self.assertLess(abs(m + r - float(g)), 3e-7)
    # remap=False: no flips, the strain itself.
    proto = self._protocol(lambda t: (3.7 + 0.0 * t, 0.0 * t, 0.0 * t),
                           remap=False)
    m, r = proto.reduced(0)
    self.assertEqual(int(m[0]), 0)
    np.testing.assert_allclose(float(r[0]), 3.7, rtol=1e-7)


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


PROTOCOLS = [
    dict(testcase_name='_float_steady', kind='float_steady'),
    dict(testcase_name='_integer_steady', kind='integer_steady'),
    dict(testcase_name='_float_oscillatory', kind='oscillatory'),
]


class ShearIntegratorTest(test_util.JAXMDTestCase):

  def _brownian(self, sched, dt, L=10.0, t0=0.0, energy_fn=None):
    disp, shift, box_of = space.shearing(L * jnp.eye(3, dtype=jnp.float32),
                                         remap=True)
    e = energy_fn or energy.soft_sphere_pair(disp, sigma=2.0, epsilon=10.0)
    init, apply = simulate.brownian_with_shear(
        e, shift, dt, 1.0, 1.0, shear_schedule=sched, t0=t0)
    return init, jax.jit(apply), box_of

  def test_brownian_through_flips(self):
    """Integer schedule, Pe = 5, dt = 1e-3: flips at steps 100, 300, 500
    (exact ties); the trajectory stays continuous and the state's flip counts
    match the schedule and its driver-side remap."""
    rate, dt, steps = 5, 1e-3, 600
    sched = space.integer_shear_schedule(rate, dt)
    init, apply, box_of = self._brownian(sched, dt)
    R0 = _lattice(3, 10.0)
    st = init(jax.random.PRNGKey(0), R0)
    real0 = np.asarray(space.transform(simulate.shear_box(box_of, st), R0))
    reals, boxes = [], []
    for _ in range(steps):
      predicted = sched.remap(st.position, st.step)
      st = apply(st)
      dpos = np.asarray(st.position) - np.asarray(predicted)
      self.assertLess(np.max(np.abs(dpos - np.round(dpos))), 0.05)
      self.assertEqual(int(st.shear_flip[0]), int(sched(st.step)[0]))
      box = simulate.shear_box(box_of, st)
      np.testing.assert_array_equal(np.asarray(box),
                                    np.asarray(box_of(**sched.shear_kwargs(st.step))))
      boxes.append(np.asarray(box))
      reals.append(np.asarray(space.transform(box, st.position)))
    self.assertEqual(int(st.shear_flip[0]), 3)
    na = _max_nonaffine(real0, np.stack(reals), boxes, rate, dt)
    self.assertLess(na, 0.5)

  @parameterized.named_parameters(PROTOCOLS)
  def test_driver_neighbor_list_through_flips(self, kind):
    """A driver that updates its own neighbour list from the state's box
    (`shear_box`) stays consistent with the integrator through flips: the
    float32 steady protocol at Pe = 5, dt = 1e-4 (exact tie at step 1000,
    where recomputing floor(Pe t + 1/2) in the driver used to disagree), the
    integer schedule, and an oscillatory protocol flipping both ways."""
    dt, steps, L, N = 1e-4, 1050, 8.0, 64
    sched, expected = {
        'float_steady': (lambda t: 5.0 * t, [(1000, 1)]),
        'integer_steady': (space.integer_shear_schedule(5, '1e-4'), [(1000, 1)]),
        'oscillatory': (lambda t: 0.7 * jnp.sin(2 * jnp.pi * t / 0.1), None),
    }[kind]
    disp, shift, box_of = space.shearing(L * jnp.eye(3, dtype=jnp.float32),
                                         remap=True)
    neighbor_fn, e_nl = energy.soft_sphere_neighbor_list(
        disp, L * jnp.eye(3), sigma=1.0, fractional_coordinates=True,
        dr_threshold=0.3, capacity_multiplier=3.0,
        format=partition.OrderedSparse)
    e_bf = energy.soft_sphere_pair(disp, sigma=1.0)

    def efn(R, **kw):
      nb = kw.pop('interaction_neighbor')
      return e_nl(R, neighbor=nb, **kw)
    init, apply = simulate.brownian_with_shear(efn, shift, dt, 1.0, 1.0,
                                               shear_schedule=sched)
    key = jax.random.PRNGKey(3)
    R0 = jax.random.uniform(key, (N, 3))
    nb = neighbor_fn.allocate(R0, box=box_of(gamma_xy=0.0),
                              build_box=box_of(gamma_xy=-0.5))
    st = init(key, R0, interaction_neighbor=nb)

    def one(c, _):
      st, nb = c
      st = apply(st, interaction_neighbor=nb)
      box = simulate.shear_box(box_of, st)
      nb = nb.update(st.position, box=box)
      return (st, nb), (st.shear_flip[0], space.transform(box, st.position),
                        box, nb.did_buffer_overflow)
    real0 = space.transform(simulate.shear_box(box_of, st), st.position)
    (st, nb), (flips, real, boxes, overflow) = jax.jit(
        lambda c: jax.lax.scan(one, c, None, length=steps))((st, nb))
    self.assertFalse(bool(np.any(np.asarray(overflow))))
    flips = np.asarray(flips)
    changes = [(int(k) + 1, int(flips[k])) for k in np.nonzero(np.diff(
        np.r_[0, flips]))[0]]
    if expected is not None:
      self.assertEqual(changes, expected)
    else:
      self.assertEqual([m for _, m in changes], [1, 0, -1, 0])
    # Per-step displacement (minimum image): Brownian + soft repulsion only.
    r = np.concatenate([np.asarray(real0)[None], np.asarray(real)], 0)
    worst = 0.0
    for k in range(steps):
      H = np.asarray(boxes[k], np.float64)
      ds = np.linalg.solve(H, (r[k + 1] - r[k]).T).T
      ds -= np.round(ds)
      worst = max(worst, float(np.abs(ds @ H.T).max()))
    self.assertLess(worst, 0.2)
    tilt = simulate._tilt_kwargs(3, st.shear_tilt)
    np.testing.assert_allclose(float(e_nl(st.position, neighbor=nb, **tilt)),
                               float(e_bf(st.position, **tilt)), rtol=1e-5)

  def test_brownian_restart_bitwise(self):
    """Integer schedule: N + checkpoint (positions, key, global step) + N
    == 2N steps, bitwise."""
    sched = space.integer_shear_schedule(50, 1e-3)
    init, apply, _ = self._brownian(sched, 1e-3)
    R0 = _lattice(3, 10.0)
    full = init(jax.random.PRNGKey(1), R0)
    for _ in range(40):
      full = apply(full)
    half = init(jax.random.PRNGKey(1), R0)
    for _ in range(10):
      half = apply(half)
    k0 = sched.global_step(half.step)          # global step 10: an exact tie
    init_b, apply_b, _ = self._brownian(sched.restart(k0), 1e-3)
    st = init_b(half.rng, half.position)
    for _ in range(30):
      st = apply_b(st)
    np.testing.assert_array_equal(_bits(st.position), _bits(full.position))
    np.testing.assert_array_equal(np.asarray(st.shear_flip),
                                  np.asarray(full.shear_flip))

  def test_float_restart_keeps_checkpoint_basis(self):
    """A float protocol restarted at a tie: positions written in the basis
    before the flip (`init_fn(..., shear_flip=...)`) are remapped to the basis
    of the restart step, so the real configuration is unchanged."""
    dt = 1e-3
    proto = lambda t: 5.0 * t                    # tie at t = 0.1 (step 100)
    init, apply, box_of = self._brownian(proto, dt, t0=0.1)
    R0 = _lattice(3, 10.0)
    st = init(jax.random.PRNGKey(4), R0, shear_flip=jnp.zeros(3, jnp.int32))
    self.assertEqual(int(st.shear_flip[0]), 1)
    self.assertLess(float(st.shear_tilt[0]), -0.4999)
    # Real positions in the checkpoint's box (tilt 0.5 in basis 0 is the
    # lattice-equivalent box of tilt -0.5 in basis 1).
    H_ckpt = np.diag([10.0, 10.0, 10.0]); H_ckpt[0, 1] = 5.0
    real_ckpt = np.asarray(R0, np.float64) @ H_ckpt.T
    H = np.asarray(simulate.shear_box(box_of, st), np.float64)
    real = np.asarray(st.position, np.float64) @ H.T
    ds = np.linalg.solve(H, (real - real_ckpt).T).T
    ds -= np.round(ds)
    self.assertLess(np.abs(ds @ H.T).max(), 1e-4)

  def test_hard_sphere_oscillatory_protocol_through_flips(self):
    """brownian_hard_sphere under gamma = 0.7 sin(w t): flips +1, 0, -1, 0
    at the expected steps (remapped inside the step), no jumps."""
    out = shear_protocol_utils.run_oscillatory('hard_sphere')
    self.assertEqual(out['flips'], shear_protocol_utils.EXPECTED_FLIPS)
    self.assertEqual(out['errors'], 0)
    self.assertLess(out['max_tilt_error'], 2e-5)
    self.assertLess(out['max_nonaffine'], 0.3)


if __name__ == '__main__':
  absltest.main()
