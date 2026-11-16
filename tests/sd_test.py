"""Focused validation of Fast Stokesian Dynamics.

The suite deliberately tests physical or numerical contracts at the highest
useful level.  It avoids duplicating the detailed RPY tests and avoids costly
statistical assertions whose failure is dominated by Monte-Carlo noise.

Run this file separately from ``rpy_*`` tests: the two families intentionally
exercise different hydro precision configurations.
"""

import math
from pathlib import Path

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jax_md import partition  # noqa: E402
from jax_md import simulate  # noqa: E402
from jax_md import space  # noqa: E402
from jax_md.hydro import rpy_moments  # noqa: E402
from jax_md.hydro import sd_brownian as sdb  # noqa: E402
from jax_md.hydro import sd_nearfield as nf  # noqa: E402
from jax_md.hydro import sd_nearfield_table as nf_table  # noqa: E402
from jax_md.hydro import sd_saddle as sad  # noqa: E402
from jax_md.hydro.rpy import build_rpy_mobility  # noqa: E402


A = 1.0
ETA = 1.0
BASIS = np.asarray(rpy_moments.stresslet_basis())
RHAT = np.array([0.3, -0.4, math.sqrt(0.75)])

# Packed [U(3), Omega(3), E5(5)] indices for a two-particle grand matrix.
_IFU = np.r_[0:6, 11:17]
_IE_I = np.r_[6:11]
_IE_J = np.r_[17:22]
_IE = np.r_[6:11, 17:22]

# Independent Townsend/Wilson two-sphere values, converted once into the FSD
# table convention.  Keeping these literal makes the runtime oracle independent
# of both the table generator and the shipped table.
_PAIR_SCALARS = {
    2.005: np.array([
        52.18825016950404, -51.54298449470776,
        1.8813700074248798, -1.1567049070814583,
        -0.7259808104248934, 0.8841787388871303,
        1.3979844558807362, -0.1959275527211423,
        2.356637478972305, 0.31879250724544633,
        50.883004191923234, -51.06547259756148,
        0.34852534113042044, -0.37429653207522695,
        0.08034804760297519, 0.6693842956055545,
        34.92823643113736, 33.97168122222765,
        1.6900814634820769, -0.05011458859471593,
        1.1367890360525665, -0.07813754264265238,
    ]),
    3.0: np.array([
        1.368479600628467, -0.6701750405804603,
        1.0921017532788453, -0.29717585807878205,
        -0.037830989878950554, 0.12359209365513402,
        1.3359455389850023, -0.04952713689661845,
        1.3573142853416469, 0.028886220267292463,
        0.21729219049664242, -0.35351878137362786,
        0.010802950795687008, -0.01933216822930419,
        -0.002083141768536475, 0.06420779721016676,
        1.2059437711814993, 0.2025166337689191,
        1.1272664508578614, -0.06798850728931624,
        1.1116889312040283, -0.009142833104293615,
    ]),
}

# FSD Lubrication.cu tensor output at a=1.7, eta=0.8, s=2.3 and RHAT for the
# two fixed generalized velocities below.  This was transcribed/evaluated once,
# rather than generated through the JAX tensor assembly under test.
_TENSOR_GI = np.array([
    0.1257302210933933, -0.1321048632913019, 0.6404226504432821,
    0.10490011715303971, -0.535669373161111, 0.36159505490948474,
    1.3040000451301372, 0.9470809631292422, -0.7037352358069926,
    -1.2654214710460525, -0.6232744625373522,
])
_TENSOR_GJ = np.array([
    0.0413259793472436, -2.3250307746388343, -0.21879166393254573,
    -1.2459109472530652, -0.7322673547034516, -0.5442589828573099,
    -0.31630015636915454, 0.4116305363741328, 1.0425133694426776,
    -0.12853466294403426, 1.3664634705496859,
])
_TENSOR_OUTPUT = np.array([
    -1.7297586684424382, 2.758425543474212, -1.6959776807336429,
    -0.9229417280282602, 1.7491081561874269, 1.6432620219393241,
    3.6566843296487423, -4.354292121606375, 2.851463751866591,
    -0.5832382013184585, -2.0277878765163333,
])


def _rel(actual, expected):
  actual = np.asarray(actual, dtype=np.float64)
  expected = np.asarray(expected, dtype=np.float64)
  return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-15)


def _maxrel(actual, expected):
  actual = np.asarray(actual, dtype=np.float64)
  expected = np.asarray(expected, dtype=np.float64)
  return np.max(np.abs(actual - expected)) / max(np.max(np.abs(expected)), 1e-15)


def _saddle(cart, box_length, **kwargs):
  """Build the SD saddle solve for Cartesian points in a cubic box."""
  box = jnp.eye(3) * box_length
  displacement_fn, shift_fn = space.periodic_general(
      box, fractional_coordinates=True)
  positions = jnp.asarray((np.asarray(cart) % box_length) / box_length)
  params = dict(xi=0.8, P=12, Mgrid=32, gmres_tol=1e-10,
                gmres_restart=50, gmres_maxiter=6)
  params.update(kwargs)
  init_fn, solve_fn = sad.build_saddle_solve(
      (displacement_fn, shift_fn), A, ETA, **params)
  return init_fn(positions), solve_fn, positions, shift_fn


def _mobility_and_stresslet(solve_fn, state, positions, n, **kwargs):
  """Assemble mobility and stresslet response from generalized-force probes."""
  mobility = np.zeros((6 * n, 6 * n))
  stresslet = np.zeros((5 * n, 6 * n))
  for column in range(6 * n):
    force = np.zeros((n, 3))
    torque = np.zeros((n, 3))
    particle, component = divmod(column, 6)
    (force if component < 3 else torque)[particle, component % 3] = 1.0
    U, Omega, S5, _q11, info = solve_fn(
        state, positions, jnp.asarray(force), jnp.asarray(torque), **kwargs)
    if 'rel_residual' in info:
      assert float(info['rel_residual']) <= 1e-8
    mobility[:, column] = np.concatenate(
        [np.asarray(U), np.asarray(Omega)], axis=1).reshape(-1)
    stresslet[:, column] = np.asarray(S5).reshape(-1)
  return mobility, stresslet


def _pair_grand_blocks(solve_fn, state, positions):
  """Recover all four grand-resistance blocks from a two-sphere solve."""
  mobility, stresslet = _mobility_and_stresslet(
      solve_fn, state, positions, 2)
  velocity_from_strain = np.zeros((12, 5))
  stresslet_from_strain = np.zeros((10, 5))
  for column in range(5):
    E5 = np.zeros(5)
    E5[column] = 1.0
    U, Omega, S5, _q11, info = solve_fn(
        state, positions, E_inf=jnp.asarray(E5))
    assert float(info['rel_residual']) <= 1e-8
    velocity_from_strain[:, column] = np.concatenate(
        [np.asarray(U), np.asarray(Omega)], axis=1).reshape(-1)
    stresslet_from_strain[:, column] = np.asarray(S5).reshape(-1)

  r_fu = np.linalg.inv(mobility)
  r_fe = r_fu @ velocity_from_strain
  r_su = -stresslet @ r_fu
  r_se = stresslet_from_strain + r_su @ velocity_from_strain
  return dict(FU=r_fu, FE=r_fe, SU=r_su, SE=r_se)


def _pair_reference_blocks(s):
  """Grand-resistance blocks from independent literal two-sphere scalars."""
  scalars = jnp.asarray(_PAIR_SCALARS[s])[None, :]
  rhat = jnp.asarray(RHAT)[None, :]
  self_ij, cross_ij = nf._build_pair_operators(rhat, scalars, A, ETA)
  self_ji, cross_ji = nf._build_pair_operators(-rhat, scalars, A, ETA)
  resistance = np.zeros((22, 22))
  resistance[:11, :11] = np.asarray(self_ij[0])
  resistance[:11, 11:] = np.asarray(cross_ij[0])
  resistance[11:, 11:] = np.asarray(self_ji[0])
  resistance[11:, :11] = np.asarray(cross_ji[0])
  return dict(
      FU=resistance[np.ix_(_IFU, _IFU)],
      FE=(resistance[np.ix_(_IFU, _IE_I)]
          + resistance[np.ix_(_IFU, _IE_J)]),
      SU=resistance[np.ix_(_IE, _IFU)],
      SE=(resistance[np.ix_(_IE, _IE_I)]
          + resistance[np.ix_(_IE, _IE_J)]),
  )


def _hard_sphere_config(n, box_length, seed, min_gap):
  """Deterministic random-sequential-addition sphere configuration."""
  rng = np.random.default_rng(seed)
  points = []
  for _ in range(2_000_000):
    if len(points) == n:
      return np.asarray(points)
    candidate = rng.uniform(0.0, box_length, 3)
    if all(np.linalg.norm(
        (candidate - point)
        - box_length * np.round((candidate - point) / box_length))
           >= 2 * A + min_gap for point in points):
      points.append(candidate)
  raise RuntimeError(f'could not place {n} spheres in L={box_length}')


def test_nearfield_reference_tensor_and_units():
  """Pin the table, tensor transcription, prefactors and dimensional powers."""
  table = nf_table.load_resistance_table()
  assert table.vals.shape == (2000, 22)
  assert float(table.dist[0] - 2.0) == pytest.approx(1e-8, rel=1e-7)
  assert float(table.dist[-1]) == pytest.approx(4.0)
  np.testing.assert_array_equal(
      nf_table.interpolate_scalars(4.0, A, table), np.zeros(22))

  # Deep-gap analytic limits, beyond the range of the legacy FSD table.
  for gap in (2e-8, 5e-7, 2e-6, 2e-5, 5e-5):
    scalars = np.asarray(nf_table.interpolate_scalars(
        2.0 + gap, A, table, min_gap=0.0))
    xa11 = scalars[nf_table.COLUMN_INDEX['XA11']]
    assert xa11 == pytest.approx(0.25 / gap, rel=2e-3)
  gaps = np.geomspace(2e-8, 1e-6, 8)
  ya11 = [np.asarray(nf_table.interpolate_scalars(
      2.0 + gap, A, table, min_gap=0.0))[
          nf_table.COLUMN_INDEX['YA11']] for gap in gaps]
  assert np.polyfit(np.log(1.0 / gaps), ya11, 1)[0] == pytest.approx(
      1.0 / 6.0, abs=5e-3)

  # Agreement with rows from the independently retained legacy FSD table.
  legacy_path = (Path(__file__).parents[1] / 'jax_md' / 'hydro' / 'data'
                 / 'resistance_table_legacy.npz')
  with np.load(legacy_path, allow_pickle=False) as legacy:
    for gap in (1e-4, 2e-4, 1e-3, 1e-2, 2e-2, 0.1, 0.5, 1.0):
      row = int(np.argmin(np.abs(legacy['dist'] - (2.0 + gap))))
      separation = float(legacy['dist'][row])
      expected = legacy['vals'][row]
      actual = np.asarray(nf_table.interpolate_scalars(
          separation, A, table, min_gap=0.0))
      scaled_error = np.max(
          np.abs(actual - expected) / np.maximum(np.abs(expected), 1.0))
      assert scaled_error < 5e-3, (gap, scaled_error)

  # Literal non-unit tensor golden pins all coefficient families and signs.
  a, eta, s = 1.7, 0.8, 2.3
  scalars = nf_table.interpolate_scalars(a * s, a, table)[None, :]
  self_block, cross_block = nf._build_pair_operators(
      jnp.asarray(RHAT)[None, :], scalars, a, eta)
  actual = np.asarray(self_block[0]) @ _TENSOR_GI
  actual += np.asarray(cross_block[0]) @ _TENSOR_GJ
  np.testing.assert_allclose(actual, _TENSOR_OUTPUT, rtol=0.0, atol=1e-10)

  # Physical squeeze coefficient and every Stokes dimensional a-power.
  gap = 5e-3
  pair = np.asarray(nf.pair_grand_resistance(RHAT, 2.0 + gap, A, ETA))
  squeeze = np.zeros(22)
  squeeze[:3] = RHAT
  squeeze[11:14] = -RHAT
  expected = 6.0 * np.pi * ETA * A * 0.5 / gap
  assert abs((pair @ squeeze)[0:3] @ RHAT - expected) / expected < 0.05

  weights = np.tile(np.r_[np.zeros(3), np.ones(8)], 2)
  powers = 1 + weights[:, None] + weights[None, :]
  r1 = np.asarray(nf.pair_grand_resistance(RHAT, 2.05, 1.0, ETA))
  r2 = np.asarray(nf.pair_grand_resistance(RHAT, 4.10, 2.0, ETA))
  live = np.abs(r1) > 1e-9 * np.max(np.abs(r1))
  np.testing.assert_allclose(
      (r2 / np.where(live, r1, 1.0))[live], (2.0 ** powers)[live],
      rtol=1e-10, atol=0.0)


def test_two_sphere_grand_resistance():
  """End-to-end periodic SD resistance against exact unbounded pair theory."""
  box_length = 30.0
  center = np.full(3, box_length / 2)
  # The measured maxima are 1.41e-3 and 5.04e-2 respectively; the latter is
  # the expected finite-periodic-box discrepancy from an unbounded reference.
  for separation, tolerance in ((2.005, 3e-3), (3.0, 6e-2)):
    cart = np.stack([
        center - 0.5 * separation * RHAT,
        center + 0.5 * separation * RHAT,
    ])
    state, solve_fn, positions, _shift_fn = _saddle(
        cart, box_length, xi=0.6, P=16, Mgrid=48)
    actual = _pair_grand_blocks(solve_fn, state, positions)
    expected = _pair_reference_blocks(separation)

    for block in ('FU', 'FE', 'SU', 'SE'):
      error = _maxrel(actual[block], expected[block])
      assert error <= tolerance, (separation, block, error)

    assert _maxrel(actual['FU'], actual['FU'].T) < 1e-9
    su_total = actual['SU'][:5] + actual['SU'][5:]
    assert _maxrel(actual['FE'], su_total.T) < 1e-9
    se_total = actual['SE'][:5] + actual['SE'][5:]
    assert _maxrel(se_total, se_total.T) < 1e-9
    assert np.linalg.eigvalsh(
        0.5 * (actual['FU'] + actual['FU'].T)).min() > 0


def test_single_sphere_and_zero_nearfield_limits():
  """Recover analytic sphere laws and the constrained-RPY degenerate limit."""
  box_length = 30.0
  cart = np.array([[box_length / 2] * 3])
  state, solve_fn, positions, _ = _saddle(
      cart, box_length, xi=0.6, P=16, Mgrid=48)

  force = jnp.array([[1.0, 0.0, 0.0]])
  U, _Omega, _S5, _q11, info = solve_fn(state, positions, force=force)
  hasimoto = (1.0 / (6.0 * np.pi * ETA * A)
              * (1.0 - 2.837297 * A / box_length
                 + 4.0 * np.pi / 3.0 * (A / box_length) ** 3))
  assert bool(info['converged'])
  assert U[0, 0] == pytest.approx(hasimoto, rel=1e-2)

  torque = jnp.array([[0.0, 0.0, 1.0]])
  _U, Omega, _S5, _q11, _ = solve_fn(state, positions, torque=torque)
  assert Omega[0, 2] == pytest.approx(
      1.0 / (8.0 * np.pi * ETA * A ** 3), rel=1e-2)

  strain = jnp.array([[0.0, 0.25, 0.0],
                      [0.25, 0.0, 0.0],
                      [0.0, 0.0, 0.0]])
  _U, _Omega, S5, _q11, _ = solve_fn(state, positions, E_inf=strain)
  E5, _ = rpy_moments.decompose_gradient(strain)
  expected_s5 = (20.0 / 3.0) * np.pi * ETA * A ** 3 * np.asarray(E5)
  assert _rel(S5[0], expected_s5) < 2e-3

  # With R^nf disabled the SD Schur complement is constrained RPY exactly.
  n, box_length, xi = 4, 12.0, 1.0
  cart = np.array([[1.0, 1.0, 1.0], [4.0, 2.0, 2.0],
                   [2.0, 6.0, 4.0], [8.0, 8.0, 7.0]])
  box = jnp.eye(3) * box_length
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  positions = jnp.asarray(cart / box_length)
  forces = jax.random.normal(jax.random.PRNGKey(2), (n, 3))
  torques = jax.random.normal(jax.random.PRNGKey(3), (n, 3))
  grid = dict(P=12, Mgrid=24)

  rpy_init, rpy_apply = build_rpy_mobility(
      space_fns, A, xi, ETA, use_stresslet=True, constrained=True,
      with_torque=True, solve_tol=1e-10, solve_maxiter=60, **grid)
  (u_ref, _s_ref, omega_ref), _ = rpy_apply(
      rpy_init(positions), positions, forces, torques=torques)
  sd_init, sd_solve = sad.build_saddle_solve(
      space_fns, A, ETA, xi=xi, gmres_tol=1e-10,
      gmres_restart=60, gmres_maxiter=4, **grid)
  u_sd, omega_sd, _s5, _q11, info = sd_solve(
      sd_init(positions), positions, force=forces, torque=torques,
      zero_nearfield=True)
  assert float(info['rel_residual']) < 1e-8
  assert _rel(u_sd, u_ref) < 1e-7
  assert _rel(omega_sd, omega_ref) < 1e-7


def test_manybody_reciprocity_positive_definiteness_and_reflection():
  """Pin assembly symmetry and the vector/pseudovector parity conventions."""
  n, box_length = 4, 8.0
  cart = _hard_sphere_config(n, box_length, seed=3, min_gap=0.1)
  state, solve_fn, positions, _ = _saddle(
      cart, box_length, xi=1.0, P=12, Mgrid=24)
  mobility, stresslet = _mobility_and_stresslet(
      solve_fn, state, positions, n)
  r_fu = np.linalg.inv(mobility)
  r_su = -stresslet @ r_fu

  assert _maxrel(r_fu, r_fu.T) < 1e-10
  assert np.linalg.eigvalsh(0.5 * (r_fu + r_fu.T)).min() > 0.0

  reflection = np.diag([1.0, 1.0, -1.0])
  block6 = np.zeros((6, 6))
  block6[:3, :3] = reflection
  block6[3:, 3:] = np.linalg.det(reflection) * reflection
  transform6 = np.kron(np.eye(n), block6)
  block5 = np.einsum(
      'aij,ik,jl,bkl->ab', BASIS, reflection, reflection, BASIS)
  transform5 = np.kron(np.eye(n), block5)

  reflected_cart = (cart - box_length / 2) @ reflection.T + box_length / 2
  reflected_state, reflected_solve, reflected_pos, _ = _saddle(
      reflected_cart, box_length, xi=1.0, P=12, Mgrid=24)
  reflected_mobility, reflected_stresslet = _mobility_and_stresslet(
      reflected_solve, reflected_state, reflected_pos, n)
  reflected_fu = np.linalg.inv(reflected_mobility)
  reflected_su = -reflected_stresslet @ reflected_fu

  assert _maxrel(reflected_fu, transform6 @ r_fu @ transform6.T) < 1e-6
  assert _maxrel(reflected_su, transform5 @ r_su @ transform6.T) < 1e-6


def test_thermal_drift_directional_derivative_and_free_integrator():
  """Check both drift contractions, then exercise the implicit public step."""
  box_length, gap, kT = 20.0, 0.2, 1.0
  # Avoid an exact spectral-grid stencil boundary: the discretized spreading
  # operator is only piecewise differentiable there, so a centred RFD returns
  # the average of two one-sided derivatives while the implicit tangent returns
  # the active local branch.
  center = np.array([9.731, 10.113, 9.887])
  cart = np.stack([center - np.array([1.0 + gap / 2, 0.0, 0.0]),
                   center + np.array([1.0 + gap / 2, 0.0, 0.0])])
  state, solve_fn, positions, shift_fn = _saddle(
      cart, box_length, xi=0.8, P=12, Mgrid=32)
  key = jax.random.PRNGKey(11)
  dq6 = jax.random.normal(key, (2, 6), dtype=jnp.float64)
  h = 1e-5
  tight = dict(tol=0.0, atol=1e-12, return_residual=False)

  def response(displaced):
    U, Omega, S5, _q11, _info = solve_fn(
        state, displaced, force=dq6[:, :3], torque=dq6[:, 3:], **tight)
    velocity = np.asarray(jnp.concatenate([U, Omega], axis=-1)).reshape(-1)
    return velocity, np.asarray(S5)

  velocity_plus, stresslet_plus = response(
      shift_fn(positions, 0.5 * h * dq6[:, :3]))
  velocity_minus, stresslet_minus = response(
      shift_fn(positions, -0.5 * h * dq6[:, :3]))
  expected_velocity = kT * (velocity_plus - velocity_minus) / h
  expected_stresslet = kT * (stresslet_plus - stresslet_minus) / h
  actual_velocity, actual_stresslet = sdb.rfd_drift(
      solve_fn, state, positions, key, eps=h, kT=kT, shift_fn=shift_fn,
      atol=1e-12, return_stresslet=True)
  assert np.linalg.norm(expected_velocity) > 1e-3
  assert _rel(np.asarray(actual_velocity).reshape(-1), expected_velocity) < 1e-5
  assert _rel(actual_stresslet, expected_stresslet) < 1e-5

  implicit_velocity, implicit_stresslet = sdb.implicit_drift(
      solve_fn, state, positions, key, kT=kT, return_stresslet=True)
  assert _rel(
      np.asarray(implicit_velocity).reshape(-1), expected_velocity) < 1e-5
  assert _rel(implicit_stresslet, expected_stresslet) < 1e-5

  # The wrapper test catches state/RNG/neighbor-list wiring omitted by kernel
  # tests.  One step is enough; distributional properties are tested by the
  # deterministic square-root contracts below and in the RPY layer.
  box = jnp.eye(3) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  initial = jnp.array([[5.0, 6.0, 6.0], [7.2, 6.0, 6.0]]) / 12.0
  zero_energy = lambda R, **kwargs: jnp.sum(R * 0.0)
  init_fn, step_fn = simulate.sd(
      space_fns, zero_energy, dt=1e-3, kT=1.0, a=A, eta=ETA,
      xi=1.0, tol=None, P=8, Mgrid=16, gmres_tol=1e-5,
      gmres_restart=20, gmres_maxiter=3, mr_iters=12, nf_iters=16,
      lanczos_tol=1e-5)
  sim_state = init_fn(jax.random.PRNGKey(4), initial)
  next_state = step_fn(sim_state)
  assert int(next_state.step) == 1
  assert float(next_state.time) == pytest.approx(1e-3)
  assert np.all(np.isfinite(np.asarray(next_state.positions)))
  assert np.all(np.isfinite(np.asarray(next_state.stresslet)))
  assert not bool(next_state.sd_state.rpy.real.neighbors.did_buffer_overflow)
  assert not np.array_equal(np.asarray(next_state.positions), np.asarray(initial))


def test_sd_drift_method_selection_and_metadata():
  """Implicit defaults; RFD and no-drift diagnostics remain explicit."""
  assert simulate.sd.__kwdefaults__['drift_method'] == 'implicit'
  assert simulate.sd_with_shear.__kwdefaults__['drift_method'] == 'implicit'
  box = jnp.eye(3) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  common = dict(xi=1.0, P=6, Mgrid=12, gmres_tol=1e-5)

  _init, implicit_step = sdb.build_sd_brownian_step(
      space_fns, A, ETA, dt=1e-3, kT=1.0, **common)
  assert implicit_step.drift_method == 'implicit'
  assert implicit_step.nf_method == 'pair'
  assert implicit_step.rfd_epsilon is None
  assert implicit_step.rfd_epsilon_floor is None
  assert implicit_step.rfd_epsilon_ceiling is None
  assert implicit_step.rfd_trust_gap is None

  with pytest.warns(UserWarning, match='ignores RFD-specific option'):
    _init, ignored_step = sdb.build_sd_brownian_step(
        space_fns, A, ETA, dt=1e-3, kT=1.0,
        rfd_epsilon=1e-4, **common)
  assert ignored_step.drift_method == 'implicit'
  assert ignored_step.rfd_epsilon is None

  _init, rfd_step = sdb.build_sd_brownian_step(
      space_fns, A, ETA, dt=1e-3, kT=1.0,
      drift_method='rfd', **common)
  assert rfd_step.drift_method == 'rfd'
  assert rfd_step.rfd_epsilon is not None
  assert rfd_step.rfd_epsilon_floor is not None

  none_init, none_step = sdb.build_sd_brownian_step(
      space_fns, A, ETA, dt=1e-3, kT=1.0, drift_method='none',
      mr_iters=4, nf_iters=4, return_residual=False, **common)
  assert none_step.drift_method == 'none'
  assert none_step.rfd_epsilon is None
  positions = jnp.array([[0.40, 0.50, 0.50], [0.60, 0.50, 0.50]])
  _q_new, stresslet, info = none_step(
      none_init(positions), positions, jax.random.PRNGKey(19))
  np.testing.assert_array_equal(info['U_drift'], jnp.zeros((2, 6)))
  np.testing.assert_array_equal(info['S5_drift'], jnp.zeros((2, 5)))
  np.testing.assert_array_equal(stresslet, info['S5_main'])
  assert not any(name.startswith('drift_') for name in info)

  with pytest.raises(ValueError, match='drift_method'):
    sdb.build_sd_brownian_step(
        space_fns, A, ETA, dt=1e-3, kT=1.0,
        drift_method='unknown', **common)
  with pytest.raises(ValueError, match='nf_method'):
    sdb.build_sd_brownian_step(
        space_fns, A, ETA, dt=1e-3, kT=1.0,
        nf_method='unknown', **common)


def test_live_shear_and_public_shear_integrator():
  """Match a literal deformed box and exercise the public shear state update."""
  box_length, gamma = 16.0, 0.2
  base = box_length * jnp.eye(3)
  deformed = base.at[0, 1].set(gamma * box_length)
  positions = jnp.array([
      [0.20, 0.20, 0.20], [0.3375, 0.20, 0.20],
      [0.60, 0.55, 0.50], [0.73, 0.59, 0.52],
  ])
  force = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
  torque = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
  strain = jnp.array([[0.0, 0.2, 0.0],
                      [0.2, 0.0, 0.0],
                      [0.0, 0.0, 0.0]])
  grid = dict(a=A, eta=ETA, xi=1.0, P=10, Mgrid=20)
  shear = dict(gamma_xy=gamma, gamma_xz=0.0, gamma_yz=0.0)

  displacement_s, shift_s, box_of = space.shearing(base)
  shear_init, shear_solve = sad.build_saddle_solve(
      (displacement_s, shift_s, box_of), **grid)
  U_s, omega_s, S_s, _q11, info = shear_solve(
      shear_init(positions, **shear), positions, force=force, torque=torque,
      E_inf=strain, tol=1e-10, gmres_restart=60, gmres_maxiter=10, **shear)

  displacement_d, shift_d = space.periodic_general(
      deformed, fractional_coordinates=True)
  static_init, static_solve = sad.build_saddle_solve(
      (displacement_d, shift_d), **grid)
  U_d, omega_d, S_d, _q11, _ = static_solve(
      static_init(positions), positions, force=force, torque=torque,
      E_inf=strain, tol=1e-10, gmres_restart=60, gmres_maxiter=10)
  assert float(info['rel_residual']) < 1e-8
  assert _rel(U_s, U_d) < 1e-8
  assert _rel(omega_s, omega_d) < 1e-8
  assert _rel(S_s, S_d) < 1e-8

  shear_rate = 0.3
  schedule = lambda t: (shear_rate * t, 0.0 * t, 0.0 * t)
  zero_energy = lambda R, **kwargs: jnp.sum(R * 0.0)
  init_fn, step_fn = simulate.sd_with_shear(
      (displacement_s, shift_s, box_of), zero_energy, dt=1e-3, kT=1.0,
      a=A, eta=ETA, shear_vector_schedule=schedule, xi=1.0, tol=None,
      P=8, Mgrid=16, gmres_tol=1e-5, gmres_restart=20,
      gmres_maxiter=3, mr_iters=10, nf_iters=16, lanczos_tol=1e-5)
  sim_state = init_fn(jax.random.PRNGKey(7), positions)
  next_state = step_fn(sim_state)
  assert int(next_state.step) == 1
  assert float(next_state.time) == pytest.approx(1e-3)
  assert np.all(np.isfinite(np.asarray(next_state.positions)))
  assert np.all(np.isfinite(np.asarray(next_state.stresslet)))
  assert np.asarray(next_state.omega_inf)[2] == pytest.approx(
      -0.5 * shear_rate, rel=1e-10)
  assert not bool(next_state.sd_state.rpy.real.neighbors.did_buffer_overflow)


def test_numerical_fast_paths_and_solver_contracts():
  """Pin equivalent near-field paths, exact projection and solve reporting."""
  box = jnp.array([[20.0, 6.0, 2.0],
                   [0.0, 20.0, 3.0],
                   [0.0, 0.0, 20.0]])
  positions = jnp.array([
      [0.10, 0.10, 0.10], [0.18, 0.13, 0.11],
      [0.55, 0.52, 0.50], [0.60, 0.55, 0.52],
      [0.30, 0.80, 0.30], [0.30, 0.80, 0.4025],
      [0.85, 0.20, 0.85],
  ])
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  generalized_velocity = jax.random.normal(
      jax.random.PRNGKey(5), (len(positions), 11), dtype=jnp.float64)
  results = {}
  for fmt in (partition.NeighborListFormat.Dense,
              partition.NeighborListFormat.Sparse):
    init_fn, apply_fn = nf.build_nearfield_resistance(
        space_fns, A, ETA, neighbor_format=fmt)
    state = init_fn(positions)
    assert not bool(state.neighbors.did_buffer_overflow)
    direct, _ = apply_fn(state, positions, generalized_velocity)
    prepared = apply_fn.prepare(state, positions)
    fast = apply_fn.apply_blocks(prepared, generalized_velocity)
    np.testing.assert_allclose(fast, direct, rtol=0.0, atol=1e-12)

    embedded_fu = jnp.concatenate([
        generalized_velocity[:, :6], jnp.zeros((len(positions), 5))], axis=-1)
    np.testing.assert_allclose(
        apply_fn.apply_blocks_FU(prepared, generalized_velocity[:, :6]),
        apply_fn.apply_blocks(prepared, embedded_fu)[:, :6],
        rtol=0.0, atol=1e-12)
    diag, has_neighbor = apply_fn.diagonal_FU_mask_prepared(state, positions)
    np.testing.assert_allclose(
        nf.prepared_diag_FU(prepared), diag, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(prepared.has_neighbor, has_neighbor)
    results[fmt] = (np.asarray(fast), np.asarray(diag),
                    np.asarray(has_neighbor))

  for dense, sparse in zip(
      results[partition.NeighborListFormat.Dense],
      results[partition.NeighborListFormat.Sparse]):
    np.testing.assert_allclose(dense, sparse, rtol=0.0, atol=1e-12)

  # The Brownian projector must annihilate all six rows of an isolated sphere.
  cart = np.array([[10.0, 10.0, 10.0], [12.2, 10.0, 10.0],
                   [22.0, 22.0, 22.0]])
  state, solve_fn, pos, _ = _saddle(
      cart, 30.0, xi=0.8, P=12, Mgrid=24)
  sampler = sdb.make_nearfield_brownian_sampler(
      solve_fn, state, pos, 1.0, 1.0, preconditioned=True,
      iters=24, tol=1e-10)
  for key in jax.random.split(jax.random.PRNGKey(8), 3):
    assert float(jnp.max(jnp.abs(sampler(key)[2]))) == 0.0

  # For this 18-dimensional system Lanczos can span the full Krylov space.
  # A fixed draw must therefore equal the unique dense symmetric square root,
  # giving a noise-free fluctuation-dissipation check of the bare sampler.
  prepared = solve_fn.nf_apply.prepare(state.nf, pos)
  dense_rnf = np.zeros((18, 18))
  for column in range(18):
    basis = np.zeros((3, 6))
    basis.reshape(-1)[column] = 1.0
    dense_rnf[:, column] = np.asarray(
        solve_fn.nf_apply.apply_blocks_FU(
            prepared, jnp.asarray(basis))).reshape(-1)
  dense_rnf = 0.5 * (dense_rnf + dense_rnf.T)
  eigenvalues, eigenvectors = np.linalg.eigh(dense_rnf)
  assert eigenvalues.min() > -1e-10
  bare = sdb.make_nearfield_brownian_sampler(
      solve_fn, state, pos, 1.0, 1.0, preconditioned=False,
      iters=20, tol=1e-12)
  key = jax.random.PRNGKey(12)
  noise = np.asarray(jax.random.normal(key, (3, 6))).reshape(-1)
  expected = math.sqrt(2.0) * (
      eigenvectors @ (np.sqrt(np.clip(eigenvalues, 0.0, None))
                      * (eigenvectors.T @ noise)))
  assert _rel(np.asarray(bare(key)).reshape(-1), expected) < 1e-9

  # Report convergence from the true residual, not JAX's GMRES status code.
  forces = jax.random.normal(jax.random.PRNGKey(9), (3, 3))
  *_, info = solve_fn(state, pos, force=forces, tol=1e-8,
                      gmres_restart=50, gmres_maxiter=4)
  assert bool(info['converged'])
  assert float(info['rel_residual']) <= 1e-8
  *_, starved = solve_fn(state, pos, force=forces, tol=1e-14,
                         gmres_restart=2, gmres_maxiter=1)
  assert not bool(starved['converged'])
  assert float(starved['rel_residual']) > 1e-14
  assert int(starved['gmres_info']) == 0
