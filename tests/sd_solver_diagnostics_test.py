"""Common residual-based solver verdicts."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from jax_md.hydro import sd_krylov
from jax_md.hydro import sd_solver_diagnostics as diagnostics


@pytest.mark.parametrize('method', sd_krylov.SOLVE_METHODS)
@pytest.mark.parametrize('budget', [1, 8])
def test_status_matches_the_physical_residual(method, budget):
  matrix = jnp.diag(jnp.array([1., 2., 5., 13.]))
  rhs = jnp.ones(4)
  def solve(b):
    return sd_krylov.solve(
        lambda x: matrix @ x, b, x0=None, tol=1e-10, atol=0.,
        restart=budget, maxiter=1, M=lambda x: x, solve_method=method)
  result, info = jax.jit(solve)(rhs)
  converged = budget > 1
  assert bool(info['converged']) == converged
  assert bool(info['physical_converged']) == converged
  assert int(info['status']) == (0 if converged else 1)
  assert int(info['inner_failures']) == 0
  assert int(info['cycles']) == 1
  true_residual = jnp.linalg.norm(rhs - matrix @ result)
  np.testing.assert_allclose(info['residual_norm'], true_residual,
                             rtol=1e-12, atol=1e-15)
  np.testing.assert_equal(
      bool(true_residual <= 1e-10*jnp.linalg.norm(rhs)), converged)


@pytest.mark.parametrize('error,target,failures,expected', [
    (0., 0., 0, 0), (1e-3, 1e-3, 0, 0), (2e-3, 1e-3, 0, 1),
    (0., 1e-3, 1, 1), (float('nan'), 1., 0, -1),
    (float('inf'), float('inf'), 0, -1),
])
def test_convergence_edge_cases(error, target, failures, expected):
  _, accepted, status = jax.jit(diagnostics.convergence)(
      jnp.asarray(error), jnp.asarray(target), inner_failures=jnp.asarray(failures))
  assert int(status) == expected
  assert bool(accepted) == (expected == 0)


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_relative_residual_is_finite_for_a_zero_right_hand_side(dtype):
  zero = jnp.zeros((), dtype)
  assert float(diagnostics.relative_residual(zero, zero)) == 0.
  np.testing.assert_allclose(
      diagnostics.relative_residual(jnp.asarray(3e-4, dtype),
                                    jnp.asarray(2., dtype)), 1.5e-4, rtol=1e-6)
