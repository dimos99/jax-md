"""Flexible SD solves: residuals, adaptive inner failures, and implicit AD."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space
from jax_md.hydro import sd_inner_cg as cg, sd_krylov as krylov
from jax_md.hydro import sd_nearfield as nf
from jax_md.hydro import sd_preconditioners as pc, sd_saddle as saddle


def adaptive(matrix, tol=1e-3, maxiter=100):
  def stats(rhs):
    return cg.solve(lambda x: matrix@x, rhs, tol=tol, maxiter=maxiter)
  def apply(rhs):
    return stats(rhs)[0]
  return pc.PreparedPreconditioner(apply, False, stats, apply, stats)


def test_inner_cg_residual_zero_budget_and_breakdown():
  matrix = jnp.diag(jnp.array([1., 2., 7., 23.]))
  b = jnp.array([1., -2., 3., 4.])
  solve = jax.jit(lambda b: cg.solve(lambda x: matrix@x, b, tol=1e-10, maxiter=10))
  x, steps, failed, missed = solve(b)
  assert not failed and not missed and steps <= 10
  np.testing.assert_allclose(x, jnp.linalg.solve(matrix, b), atol=1e-10)
  x, steps, failed, missed = solve(jnp.zeros_like(b))
  assert steps == 0 and not failed and not missed
  np.testing.assert_array_equal(x, 0.)
  # An exhausted budget is a tolerance miss, not a breakdown.
  _, steps, failed, missed = cg.solve(
      lambda x: matrix@x, b, tol=1e-10, maxiter=1)
  assert steps == 1 and missed and not failed
  # Nonpositive curvature is a breakdown, and is not also reported as a miss.
  x, _, failed, missed = cg.solve(lambda x: -x, b, tol=1e-3, maxiter=5)
  assert failed and not missed and jnp.all(jnp.isfinite(x))


@pytest.mark.parametrize('method', krylov.SOLVE_METHODS)
@pytest.mark.parametrize('fixed', [True, False])
def test_krylov_against_dense(method, fixed):
  rng = np.random.default_rng(5)
  matrix = jnp.asarray(rng.normal(size=(12, 12)) + 6*np.eye(12))
  b = jnp.asarray(rng.normal(size=12))
  inverse = (lambda x: x/6) if fixed else adaptive(
      jnp.diag(jnp.linspace(1., 3., 12)))
  solve = jax.jit(lambda b, x0: krylov.solve(
      lambda x: matrix@x, b, x0=x0, tol=1e-10, atol=0., restart=8,
      maxiter=30, M=inverse, solve_method=method))
  x, info = solve(b, jnp.zeros_like(b))
  assert info['status'] == 0
  np.testing.assert_allclose(x, jnp.linalg.solve(matrix, b), atol=1e-9)
  assert 0 < info['outer_iterations'] <= 8*info['cycles']
  np.testing.assert_allclose(
      info['residual_norm'], jnp.linalg.norm(b - matrix@x), rtol=1e-6,
      atol=1e-15)
  np.testing.assert_allclose(info['rhs_norm'], jnp.linalg.norm(b))
  zero, info = solve(jnp.zeros_like(b), jnp.zeros_like(b))
  np.testing.assert_array_equal(zero, 0.)
  assert info['outer_iterations'] == 0
  warm, info = solve(b, x)
  assert info['outer_iterations'] == 0
  np.testing.assert_array_equal(warm, x)


def test_solve_method_sets_when_a_cycle_stops():
  rng = np.random.default_rng(5)
  matrix = jnp.asarray(rng.normal(size=(12, 12)) + 6*np.eye(12))
  b = jnp.asarray(rng.normal(size=12))
  results = {}
  for method in krylov.SOLVE_METHODS:
    x, info = krylov.solve(lambda x: matrix@x, b, x0=None, tol=1e-2, atol=0.,
                           restart=10, maxiter=5, M=lambda x: x/6,
                           solve_method=method)
    assert info['converged'] and info['cycles'] == 1
    results[method] = info
  # 'batched' completes the cycle and overshoots; 'incremental' leaves it at
  # the requested tolerance.
  assert results['batched']['outer_iterations'] == 10
  assert results['incremental']['outer_iterations'] < 10
  target = 1e-2*jnp.linalg.norm(b)
  assert results['batched']['residual_norm'] < 1e-3*target
  assert .01*target < results['incremental']['residual_norm'] <= target


def test_solve_method_validation():
  b = jnp.ones(3)
  with pytest.raises(ValueError, match='gmres_solve_method'):
    krylov.solve(lambda x: x, b, x0=None, tol=1e-5, atol=0., restart=2,
                 maxiter=2, M=lambda x: x, solve_method='gmres')
  with pytest.raises(ValueError, match='positive'):
    krylov.solve(lambda x: x, b, x0=None, tol=1e-5, atol=0., restart=0,
                 maxiter=2, M=lambda x: x)


def test_fgmres_limits_and_failures():
  b = jnp.arange(1., 5.)
  matrix = jnp.diag(b)
  def solve(rhs, M):
    return krylov.solve(lambda x: matrix@x, rhs, x0=None, tol=1e-8, atol=0.,
                        restart=4, maxiter=3, M=M)
  # A budget-starved inner solve misses its tolerance on every application.
  # That weakens the preconditioner, but the outer solve is judged on its own
  # physical residual: the solution and its implicit derivative are accepted.
  starved = adaptive(jnp.diag(b + 1), tol=1e-12, maxiter=1)
  x, info = solve(b, starved)
  assert info['inner_tolerance_misses'] > 0 and info['inner_failures'] == 0
  assert info['converged'] and info['status'] == 0
  np.testing.assert_allclose(x, jnp.ones(4), atol=1e-7)
  gradient = jax.grad(lambda rhs: solve(rhs, starved)[0].sum())(b)
  np.testing.assert_allclose(gradient, 1./b, rtol=1e-6)
  # A preconditioner that reports a breakdown vetoes the verdict even when
  # the physical residual passes, and the adjoint solve returns NaN.
  def flagged(rhs):
    return rhs/(b + 1), jnp.int32(1), jnp.bool_(True), jnp.bool_(False)
  apply = lambda rhs: flagged(rhs)[0]
  broken = pc.PreparedPreconditioner(apply, False, flagged, apply, flagged)
  _, info = solve(b, broken)
  assert info['physical_converged'] and info['inner_failures'] > 0
  assert not info['converged'] and info['status'] == 1
  gradient = jax.grad(lambda rhs: solve(rhs, broken)[0].sum())(b)
  assert jnp.all(jnp.isnan(gradient))
  _, info = krylov.solve(lambda x: matrix@x, b, x0=None, tol=1e-12, atol=0.,
                        restart=1, maxiter=1, M=lambda x: x)
  assert info['outer_iterations'] == 1 and info['status'] != 0
  # Happy breakdown and singular/no-progress breakdown must not divide by zero
  # or accept a nonzero physical residual.
  for coefficient, expected in [(2., True), (0., False)]:
    x, info = krylov.solve(lambda x: coefficient*x, b, x0=None,
                          tol=1e-10, atol=0., restart=4, maxiter=2,
                          M=lambda x: x)
    assert bool(info['physical_converged']) == expected
    assert jnp.all(jnp.isfinite(x))


def test_fgmres_implicit_reverse_and_forward_derivatives():
  matrix = jnp.array([[4., 1., .3], [-.2, 3., 1.], [.5, 0., 2.]])
  b = jnp.array([1., 2., -3.])
  inverse = adaptive(jnp.diag(jnp.array([1., 3., 7.])))
  def response(a, b):
    return krylov.solve(lambda x: a@x, b, x0=None, tol=1e-12, atol=0.,
                        restart=3, maxiter=5, M=inverse)[0]
  expected = jax.grad(lambda a, b: jnp.linalg.solve(a, b).sum(), (0, 1))(matrix, b)
  actual = jax.jit(jax.grad(lambda a, b: response(a, b).sum(), (0, 1)))(matrix, b)
  for x, y in zip(actual, expected):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
  tangent = jnp.ones_like(matrix)*.03
  actual = jax.jit(lambda a: jax.jvp(lambda x: response(x, b), (a,), (tangent,)))(matrix)
  expected = jax.jvp(lambda a: jnp.linalg.solve(a, b), (matrix,), (tangent,))
  for x, y in zip(actual, expected):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('method', krylov.SOLVE_METHODS)
def test_partial_block_observation_has_materialized_cotangent(method):
  def response(b):
    result, _ = krylov.solve(
        lambda x: (2*x[0]+x[1], x[0]+3*x[1]), (jnp.zeros_like(b), b),
        x0=None, tol=1e-10, atol=0., restart=4, maxiter=3,
        M=lambda x: x, solve_method=method)
    return result[1].sum()
  actual = jax.jit(jax.grad(response))(jnp.ones(2))
  np.testing.assert_allclose(actual, .4, atol=1e-10)


def test_fgmres_float32():
  matrix = jnp.array([[4., 1.], [-.2, 3.]], dtype=jnp.float32)
  rhs = jnp.array([1., 2.], dtype=jnp.float32)
  inverse = adaptive(jnp.diag(jnp.array([2., 3.], dtype=jnp.float32)))
  x, info = jax.jit(lambda b: krylov.solve(
      lambda x: matrix@x, b, x0=None, tol=1e-5, atol=0., restart=2,
      maxiter=5, M=inverse))(rhs)
  assert info['converged']
  np.testing.assert_allclose(x, jnp.linalg.solve(matrix, rhs), atol=1e-5)


def test_close_operator_saddle_drift_and_force_gradient():
  box = jnp.eye(3)*14.
  pos = jnp.array([[3., 3., 3.], [5.0001, 3., 3.],
                   [4., 5.3, 3.], [10., 10., 10.]])/14.
  init, solve = saddle.build_saddle_solve(
      space.periodic_general(box, fractional_coordinates=True), 1., 1.,
      xi=.8, P=8, Mgrid=24, preconditioner='cg', gmres_tol=1e-7)
  state = init(pos)
  prepared = jax.jit(solve.prepare_preconditioner)(state, pos)
  rhs = jax.random.normal(jax.random.PRNGKey(2), (4, 6))
  reference = saddle.assemble_stilde(np.asarray(pos@box.T), np.asarray(box),
                                      1., 1., 2.1, solve.zeta)
  actual = nf.apply_close_pair_blocks_FU(prepared.cg_data, rhs) + solve.zeta*rhs
  np.testing.assert_allclose(actual.reshape(-1), reference@np.asarray(rhs).ravel(),
                             rtol=1e-11, atol=1e-9)
  @jax.jit
  def run(rhs):
    main = solve(state, pos, force=rhs[:, :3], torque=rhs[:, 3:],
                 prepared_nf=prepared, return_residual=True)
    drift = solve.mobility_tangent(state, pos, rhs, prepared_nf=prepared,
                                   return_residual=True)
    return main, drift
  main, drift = run(rhs)
  assert main[-1]['converged'] and drift[-1]['converged']
  assert main[-1]['krylov_inner_failures'] == 0
  reference_main = solve(state, pos, force=rhs[:, :3], torque=rhs[:, 3:],
                         preconditioner='cheb', tol=1e-9, return_residual=True)
  np.testing.assert_allclose(main[0], reference_main[0], atol=1e-6, rtol=1e-4)
  reference_drift = solve.mobility_tangent(
      state, pos, rhs, preconditioner='cheb', tol=1e-9, return_residual=True)
  assert reference_drift[-1]['converged']
  for value, reference_value in zip(drift[:2], reference_drift[:2]):
    np.testing.assert_allclose(value, reference_value, atol=1e-5, rtol=3e-3)
  # Check the adjoint physical saddle solve against the established fixed map.
  def objective(force, name):
    return solve(state, pos, force=force, preconditioner=name, tol=1e-8)[0].sum()
  actual_grad = jax.jit(jax.grad(lambda f: objective(f, 'cg')))(rhs[:, :3])
  reference_grad = jax.jit(jax.grad(lambda f: objective(f, 'cheb')))(rhs[:, :3])
  np.testing.assert_allclose(actual_grad, reference_grad, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize('case', ['clean', 'starved', 'breakdown'])
def test_cg_brownian_step_acceptance_and_failure(case, monkeypatch):
  """Only an inner breakdown rejects a step whose outer residuals pass.

  ``'starved'`` gives every inner solve one iteration, so each one misses its
  tolerance; the outer solves still meet theirs and the step is accepted.
  ``'breakdown'`` makes every inner solve report a breakdown; the step is
  rejected and the configuration is left unchanged.
  """
  from jax_md.hydro import sd_brownian
  if case == 'breakdown':
    real_solve = cg.solve
    def broke_down(*args, **kwargs):
      x, iterations, _, _ = real_solve(*args, **kwargs)
      return x, iterations, jnp.bool_(True), jnp.bool_(False)
    monkeypatch.setattr(cg, 'solve', broke_down)
  box = jnp.eye(3)*12.
  pos = jnp.array([[.4, .5, .5], [.4+2.0001/12., .5, .5]])
  init, step = sd_brownian.build_sd_brownian_step(
      space.periodic_general(box, fractional_coordinates=True), 1., 1.,
      dt=1e-4, kT=1., xi=1., P=6, Mgrid=16, gmres_tol=1e-3, gmres_maxiter=20,
      inner_cg_maxiter=1 if case == 'starved' else None,
      preconditioner='cg', return_residual=True)
  q, stress, info = jax.jit(step)(init(pos), pos, jax.random.PRNGKey(17))
  assert jnp.all(jnp.isfinite(q)) and jnp.all(jnp.isfinite(stress))
  if case == 'breakdown':
    assert not info['diagnostics']['accepted']
    np.testing.assert_array_equal(q, pos)
  else:
    assert info['converged'] and info['diagnostics']['accepted']
    assert info['krylov_inner_failures'] == 0
    assert (info['krylov_inner_tolerance_misses'] > 0) == (case == 'starved')
