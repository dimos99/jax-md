"""Shared preconditioner interface and fixed-linear application contracts."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
from jax_md import space
from jax_md.hydro import sd_preconditioners as pc
from jax_md.hydro import sd_preconditioners_host as host
from jax_md.hydro import sd_saddle as saddle
from jax_md.hydro import rpy_moments


def test_projector_adjoint_and_rotation_round_trip():
  velocity = jax.random.normal(jax.random.PRNGKey(31), (3, 6))
  moment = jax.random.normal(jax.random.PRNGKey(32), (3, 11))
  np.testing.assert_allclose(
      jnp.vdot(saddle.b_apply(velocity), moment),
      jnp.vdot(velocity, saddle.bt_apply(moment)), rtol=1e-14, atol=1e-14)
  strain, omega = rpy_moments.decompose_gradient(saddle.rot_embed(velocity[:, 3:]))
  np.testing.assert_allclose(strain, 0., atol=1e-14)
  np.testing.assert_allclose(omega, velocity[:, 3:], atol=1e-14)


@pytest.mark.parametrize('name', pc.FIXED_LINEAR_NAMES)
@pytest.mark.parametrize('zero_nearfield', [False, True])
def test_shared_block_apply_jit_and_transpose(name, zero_nearfield):
  zeta = 2.
  # Scalar Schur matrix makes every approximation exact, independently of
  # the implementation, while exercising the nontrivial saddle projectors.
  resistance = 3.
  scale = zeta if zero_nearfield or name == 'jacobi' else zeta + resistance
  factor = (jnp.arange(6), jnp.zeros((6, 1), dtype=jnp.int32),
            jnp.zeros((6, 1)), jnp.full((6,), jnp.sqrt(5.)))
  host_factor = host.Ic0Preconditioner(sp.eye(6, format='csr') * 5., zeta)
  apply = pc.build(
      name, drag=pc.SphereDrag(zeta, zeta), b_apply=saddle.b_apply,
      bt_apply=saddle.bt_apply,
      rnf=lambda x: resistance*x, diagonal=lambda: jnp.full((1, 6), resistance),
      cheb_upper=lambda: 1., factor=factor, host_factor=host_factor, zero_nearfield=zero_nearfield)
  rhs = (jnp.arange(11.).reshape(1, 11), jnp.arange(6.).reshape(1, 6))
  lower = -(rhs[1] - zeta*saddle.bt_apply(rhs[0])) / scale
  expected = (zeta*rhs[0] - zeta*saddle.b_apply(lower), lower)
  actual = jax.jit(apply)(rhs)
  transposed = jax.jit(lambda x: jax.linear_transpose(apply, rhs)(x)[0])(rhs)
  for value in (actual, transposed):
    for observed, reference in zip(value, expected):
      np.testing.assert_allclose(observed, reference, rtol=1e-10, atol=1e-10)


def test_validation_and_compatibility():
  assert saddle.Ic0Preconditioner is host.Ic0Preconditioner
  assert saddle.assemble_stilde is host.assemble_stilde
  kwargs = dict(drag=pc.SphereDrag(2., 2.), b_apply=saddle.b_apply,
                bt_apply=saddle.bt_apply)
  with pytest.raises(ValueError, match='preconditioner'):
    pc.build('unknown', **kwargs)
  for name in ('ic0', 'ic0_sparse', 'cheb', 'diag'):
    with pytest.raises(ValueError, match='requires'):
      pc.build(name, **kwargs)


def test_adaptive_interface_and_shared_block_reconstruction():
  zeta = 2.
  inverse = pc.build('cg', drag=pc.SphereDrag(zeta, zeta),
      b_apply=saddle.b_apply, bt_apply=saddle.bt_apply,
      close_rnf=lambda x: 3.*x)
  rhs = (jnp.arange(11.).reshape(1, 11), jnp.arange(6.).reshape(1, 6))
  result, iterations, failed, missed = jax.jit(inverse.with_stats)(rhs)
  q = (rhs[1] - zeta*saddle.bt_apply(rhs[0])) / 5.
  expected = (zeta*rhs[0] + zeta*saddle.b_apply(q), -q)
  assert not inverse.is_fixed_linear
  assert inverse.transpose_with_stats is inverse.with_stats
  assert iterations == 1 and not failed and not missed
  for actual, reference in zip(result, expected):
    np.testing.assert_allclose(actual, reference, atol=1e-14)


def test_iteration_diagnostic_uses_shared_factory(monkeypatch):
  init, solve = saddle.build_saddle_solve(
      space.periodic_general(jnp.eye(3)*14., fractional_coordinates=True),
      1., 1., xi=.8, P=8, Mgrid=16)
  positions = jnp.array([[.3, .3, .3]])
  state = init(positions)
  original = pc.build
  calls = []
  def tracked(name, **kwargs):
    calls.append(name)
    return original(name, **kwargs)
  monkeypatch.setattr(pc, 'build', tracked)
  for name in ('jacobi', 'cheb', 'ic0'):
    _, residual, _ = solve.count_iterations(
        state, positions, force=jnp.ones((1, 3)), preconditioner=name,
        rtol=1e-6)
    assert residual < 1e-6
  assert calls == ['jacobi', 'cheb', 'ic0']


# ---------------------------------------------------------------------------
# Isolated-sphere drag model of M^-1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('a,eta', [(1., 1.), (1.7, .8)])
def test_sphere_drag_is_the_inverse_self_mobility(a, eta):
  # Self block of the grand mobility of one sphere in a large periodic box:
  # diagonal in the flat-11 layout, equal to 1/drag.moment up to the O(a/L)
  # periodic-image correction; B^T diag(moment) B is exactly diag(rigid).
  drag = pc.sphere_drag(a, eta)
  box = 60. * a
  init, solve = saddle.build_saddle_solve(
      space.periodic_general(jnp.eye(3) * box, fractional_coordinates=True),
      a, eta, xi=.5 / a, P=10, Mgrid=64)
  positions = jnp.array([[.5, .5, .5], [.1, .2, .3]])
  state = init(positions)
  grand = saddle._make_grand_mv(state.rpy, positions, None,
                                wave_static=solve.wave_static, a=a,
                                xi=solve.xi, eta=eta)
  self_block = np.array([np.asarray(grand(
      jnp.zeros((2, 11)).at[0, k].set(1.)))[0] for k in range(11)])
  off = self_block - np.diag(np.diag(self_block))
  assert np.abs(off).max() < 1e-10 * np.abs(self_block).max()
  ratio = np.diag(self_block) * drag.moment
  np.testing.assert_allclose(ratio[:3], 1., atol=.06)     # 1 - 2.84 a/L
  np.testing.assert_allclose(ratio[3:], 1., atol=2e-3)    # O((a/L)^3)
  projected = np.array([np.asarray(saddle.bt_apply(drag.moment * saddle.b_apply(
      jnp.zeros((1, 6)).at[0, k].set(1.))))[0] for k in range(6)])
  np.testing.assert_allclose(projected, np.diag(drag.rigid), rtol=1e-13,
                             atol=1e-13)
  np.testing.assert_allclose(solve.drag.rigid, drag.rigid)
  # Dimensional scaling: translation ~ eta a, couplet and rotation ~ eta a^3.
  unit = pc.sphere_drag(1., 1.)
  np.testing.assert_allclose(drag.moment / unit.moment,
                             eta * np.array([a] * 3 + [a ** 3] * 8))
  np.testing.assert_allclose(drag.rigid / unit.rigid,
                             eta * np.array([a] * 3 + [a ** 3] * 3))


@pytest.mark.parametrize('name', ['jacobi', 'diag'])
def test_block_apply_inverts_its_model_matrix(name):
  # With a per-channel drag the apply is the exact inverse of
  # P = [[D^-1, B], [B^T, -(S~ - B^T D B)]], D = diag(moment); B^T D B = Z.
  drag = pc.sphere_drag(1.3, .7)
  n = 3
  resistance = jnp.asarray(np.random.default_rng(4).uniform(1., 5., (n, 6)))
  apply = pc.build(name, drag=drag, b_apply=saddle.b_apply,
                   bt_apply=saddle.bt_apply, rnf=lambda x: resistance * x,
                   diagonal=lambda: resistance)
  schur = drag.rigid + (0. if name == 'jacobi' else resistance)
  def model(x):
    q, u = x
    lower = saddle.bt_apply(q) - (schur - drag.rigid) * u
    return q / drag.moment + saddle.b_apply(u), lower
  rhs = (jax.random.normal(jax.random.PRNGKey(5), (n, 11)),
         jax.random.normal(jax.random.PRNGKey(6), (n, 6)))
  for observed, reference in zip(model(apply(rhs)), rhs):
    np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Chebyshev-Schur: second-kind recurrence and certified spectral bounds
# ---------------------------------------------------------------------------
from jax_md.hydro import sd_nearfield as nf
from jax_md.hydro import sd_nearfield_table as nf_table

# Near-contact orientation whose dominant Jacobi-scaled Schur mode a 12-step
# power iteration from a fixed start vector misses: lambda_max is 3.956, and
# 1.2 times the Rayleigh quotient gives 2.605.
_PAIR1_DIRECTION = np.array([.937822, .008616, .347009])
_BOX = 16.


def _chebyshev_ratio(t, lo, hi, m, kind):
  """``P_m((theta - t)/delta) / P_m(theta/delta)`` for ``P = T`` (1) or ``U`` (2)."""
  theta, delta = (hi + lo) / 2, (hi - lo) / 2
  def P(x):
    previous, current = np.ones_like(x), kind * x
    for _ in range(m - 1):
      previous, current = current, 2 * x * current - previous
    return current
  return P((theta - t) / delta) / P(np.array(theta / delta))


@pytest.mark.parametrize('degree', [1, 2, 3, 8, 24])
def test_chebyshev_recurrence_is_second_kind(degree):
  # On A = diag(t) the iteration's residual 1 - t y(t) is its polynomial.
  lo, hi = 1., 4.
  t = np.linspace(lo, hi, 301)
  solve = pc._make_cheb_schur_solve(
      jnp.ones(t.shape), lambda v: jnp.asarray(t) * v, lo, hi, degree)
  residual = 1 - t * np.asarray(solve(jnp.ones(t.shape)))
  np.testing.assert_allclose(
      residual, _chebyshev_ratio(t, lo, hi, degree, 2), rtol=0, atol=1e-13)
  if degree > 1:      # negative control: it is not the first-kind polynomial
    first = _chebyshev_ratio(t, lo, hi, degree, 1)
    assert np.abs(residual - first).max() > .5 * np.abs(first).max()


@pytest.mark.parametrize('kappa', [30., 2e4, 2e7])
def test_second_kind_polynomial_is_safe_and_clusters_the_bulk(kappa):
  # |r| < 1 on [lo, hi] and 0 < r < 1 below lo, for any interval width; the
  # central 90% of the interval stays below 0.09 where the first-kind minimax
  # polynomial equioscillates at 1/T_m(theta/delta) (0.95 at kappa = 2e4).
  lo, hi, m = 1. / kappa, 1., 24
  inside = np.linspace(lo, hi, 200001)
  below = np.geomspace(lo * 1e-4, lo, 2001)[:-1]
  second = _chebyshev_ratio(inside, lo, hi, m, 2)
  assert np.abs(second).max() < 1
  low = _chebyshev_ratio(below, lo, hi, m, 2)
  assert low.min() > 0 and low.max() < 1
  bulk = (inside > lo + .05 * (hi - lo)) & (inside < hi - .05 * (hi - lo))
  assert np.abs(second[bulk]).max() < .09
  if kappa >= 2e4:
    assert np.abs(_chebyshev_ratio(inside, lo, hi, m, 1)[bulk]).max() > .9


def _clamp(monkeypatch, gap):
  monkeypatch.setenv('JAX_MD_SD_MIN_GAP', str(gap))
  monkeypatch.setattr(nf_table, 'REGULARIZATION_INDEX',
                      nf_table._resolve_regularization_index(np.float64))


def _pair(direction, center, gap):
  direction = np.asarray(direction) / np.linalg.norm(direction)
  half = (1. + gap / 2) * direction
  return np.array([center - half, center + half])


def _cluster(a):
  rng = np.random.default_rng(7)
  cart = [np.full(3, 8.)]
  while len(cart) < 9:
    step = rng.normal(size=3)
    trial = (cart[rng.integers(len(cart))] + 2 * a *
             (1 + rng.uniform(1e-4, 3e-2)) * step / np.linalg.norm(step))
    if all(np.linalg.norm(trial - c) > 2 * a for c in cart):
      cart.append(trial)
  return np.array(cart)


_CONFIGS = {
    'pair1': (1., 1 / (6 * np.pi), lambda a: _pair(_PAIR1_DIRECTION, 8., 2e-4)),
    'periodic_pair': (1., 1 / (6 * np.pi),
                      lambda a: _pair([1., .3, -.2], np.zeros(3), 1e-3)),
    'nonunit_cluster': (1.7, .8, _cluster),
}


def _prepared_and_dense(name):
  a, eta, make = _CONFIGS[name]
  cart = make(a) % _BOX
  zeta = 6 * np.pi * eta * a
  init, apply = nf.build_nearfield_resistance(space.periodic_general(_BOX), a, eta)
  frac = jnp.asarray(cart / _BOX)
  prepared = apply.prepare(init(frac), frac)
  n = cart.shape[0]
  # The operator the Chebyshev preconditioner actually applies, column by column.
  columns = jax.vmap(lambda e: zeta * e + apply.apply_blocks_FU(
      prepared, e.reshape(n, 6)).reshape(-1))(jnp.eye(6 * n))
  applied = np.asarray(columns).T
  independent = host.assemble_stilde(
      cart, np.eye(3) * _BOX, a, eta, 4. * a, zeta).toarray()
  np.testing.assert_allclose(applied, independent, rtol=0,
                             atol=1e-12 * np.abs(independent).max())
  return prepared, zeta, applied


def _dense_bounds(S):
  d = np.diag(S)
  H = S / np.sqrt(np.outer(d, d))
  n = H.shape[0] // 6
  block = lambda p, q: H[6 * p:6 * p + 6, 6 * q:6 * q + 6]
  row_sum = np.abs(H).sum(axis=1).max()
  block_bound = max(
      np.linalg.eigvalsh(block(p, p))[-1]
      + sum(np.linalg.norm(block(p, q), 2) for q in range(n) if q != p)
      for p in range(n))
  return np.linalg.eigvalsh(H)[-1], row_sum, block_bound


@pytest.mark.parametrize('name', sorted(_CONFIGS))
def test_prepared_bounds_match_dense_gershgorin(monkeypatch, name):
  _clamp(monkeypatch, 1e-3)
  prepared, zeta, S = _prepared_and_dense(name)
  lam_max, row_sum, block_bound = _dense_bounds(S)
  scalar = float(nf.prepared_gershgorin_FU(prepared, zeta))
  blocked = float(nf.prepared_block_gershgorin_FU(prepared, zeta))
  combined = float(nf.prepared_cheb_upper_FU(prepared, zeta, block=True))
  assert lam_max <= row_sum <= scalar <= row_sum * (1 + 1e-12)
  assert lam_max <= block_bound <= blocked <= block_bound * (1 + 1e-12)
  assert combined == min(scalar, blocked)


@pytest.mark.parametrize('name', sorted(_CONFIGS))
def test_gershgorin_margin_certifies_float32(monkeypatch, name):
  # Bound computed in float32 must enclose the exact (float64) spectrum and
  # row sums of the float32-stored matrix; without the margin it need not.
  _clamp(monkeypatch, 1e-3)
  prepared, zeta, _ = _prepared_and_dense(name)
  prepared32 = prepared._replace(
      self_blocks=prepared.self_blocks.astype(jnp.float32),
      cross_blocks=prepared.cross_blocks.astype(jnp.float32))
  scalar32 = nf.prepared_gershgorin_FU(prepared32, jnp.float32(zeta))
  assert scalar32.dtype == jnp.float32
  stored = prepared._replace(
      self_blocks=prepared32.self_blocks.astype(jnp.float64),
      cross_blocks=prepared32.cross_blocks.astype(jnp.float64))
  n = prepared.self_blocks.shape[0]
  zeta32 = float(np.float32(zeta))
  S = np.asarray(jax.vmap(lambda e: zeta32 * e + nf.apply_prepared_blocks_FU(
      stored, e.reshape(n, 6)).reshape(-1))(jnp.eye(6 * n))).T
  lam_max, row_sum, _ = _dense_bounds(S)
  assert lam_max <= row_sum <= float(scalar32) <= row_sum * (1 + 1e-4)


def test_cheb_certified_bound_on_near_contact_pair(monkeypatch):
  _clamp(monkeypatch, 1e-3)
  prepared, zeta, S = _prepared_and_dense('pair1')
  lam_max = _dense_bounds(S)[0]
  diag_S = jnp.asarray(np.diag(S).reshape(2, 6))
  S_jnp = jnp.asarray(S)
  stil = lambda v: (S_jnp @ v.reshape(-1)).reshape(v.shape)
  lo, hi = pc._cheb_bounds(
      diag_S, lambda: nf.prepared_gershgorin_FU(prepared, zeta), drag=zeta)
  assert hi >= lam_max

  def amplification(upper):
    solve = pc._make_cheb_schur_solve(diag_S, stil, lo, upper, 24)
    inverse = np.asarray(jax.vmap(
        lambda e: solve(e.reshape(2, 6)).reshape(-1))(jnp.eye(12))).T
    return np.abs(np.linalg.eigvals(np.eye(12) - inverse @ S)).max()
  # Spectrum inside [lo, hi]: the second-kind bound rho <= (m+1)/U_m(theta/delta),
  # attained at the interval ends.
  # Negative control: the power-iteration interval end (2.605) amplifies.
  lo, hi = float(lo), float(hi)
  guarantee = abs(_chebyshev_ratio(np.array(lo), lo, hi, 24, 2))
  assert amplification(hi) <= guarantee * (1 + 1e-8) < 1
  assert amplification(2.605) > 1e6

  init, solve = saddle.build_saddle_solve(
      space.periodic_general(_BOX), 1., 1 / (6 * np.pi),
      xi=.5, rcut=7.9, Mgrid=24, P=8, gmres_tol=1e-10)
  positions = jnp.asarray(_pair(_PAIR1_DIRECTION, 8., 2e-4) / _BOX)
  load = np.random.default_rng(922).normal(size=(2, 6))
  load[:, :3] -= load[:, :3].mean(0)
  state = init(positions)
  results = {}
  for method in ('cheb', 'diag'):
    u, w, _, _, info = solve(state, positions, force=jnp.asarray(load[:, :3]),
                             torque=jnp.asarray(load[:, 3:]),
                             preconditioner=method)
    assert bool(info['converged']) and info['rel_residual'] < 1e-10
    results[method] = np.column_stack([u, w])
  np.testing.assert_allclose(results['cheb'], results['diag'], rtol=0,
                             atol=1e-9 * np.abs(results['diag']).max())


def test_cheb_bound_validation():
  with pytest.raises(ValueError, match='cheb_bound'):
    saddle.build_saddle_solve(space.periodic_general(14.), 1., 1., xi=.8,
                              P=8, Mgrid=16, cheb_bound='power')


_FLOAT32_SCRIPT = '''
import numpy as np, jax.numpy as jnp
from jax_md import space
from jax_md.hydro import sd_saddle
from jax_md.hydro.rpy_real_det_helpers import REAL_DTYPE
assert REAL_DTYPE == jnp.float32
for direction in ([.937822, .008616, .347009], [.0424531, .93690051, .34700888]):
  d = np.asarray(direction) / np.linalg.norm(direction)
  positions = jnp.asarray(np.array([8 - 1.0001 * d, 8 + 1.0001 * d]) / 16.,
                          jnp.float32)
  load = np.random.default_rng(922).normal(size=(2, 6))
  load[:, :3] -= load[:, :3].mean(0)
  init, solve = sd_saddle.build_saddle_solve(
      space.periodic_general(16.), 1., 1 / (6 * np.pi),
      xi=.5, rcut=7.9, Mgrid=24, P=8, gmres_tol=1e-5)
  state = init(positions)
  out = {}
  for method in ('cheb', 'diag'):
    u, w, _, _, info = solve(
        state, positions, force=jnp.asarray(load[:, :3], jnp.float32),
        torque=jnp.asarray(load[:, 3:], jnp.float32), preconditioner=method)
    assert bool(info['converged']), (direction, method, info['rel_residual'])
    out[method] = np.column_stack([u, w])
  scale = np.abs(out['diag']).max()
  assert np.abs(out['cheb'] - out['diag']).max() < 1e-4 * scale
print('OK')
'''


def test_cheb_near_contact_pairs_converge_in_float32():
  # Library dtype is fixed at import, so float32 needs a fresh interpreter.
  import os, subprocess, sys
  env = {k: v for k, v in os.environ.items() if k != 'JAX_ENABLE_X64'}
  env.update(JAX_ENABLE_X64='0', JAX_MD_SD_MIN_GAP='0.001')
  result = subprocess.run([sys.executable, '-c', _FLOAT32_SCRIPT], env=env,
                          capture_output=True, text=True, timeout=600)
  assert result.returncode == 0 and 'OK' in result.stdout, result.stderr[-2000:]
