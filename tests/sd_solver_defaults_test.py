"""Convergence of the saddle defaults near lubrication contact."""

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np
import pytest

from jax_md import space
from jax_md.hydro import sd_brownian, sd_saddle


@pytest.mark.parametrize('tolerance', [1e-3, 1e-5])
def test_default_solver_converges_with_near_contact_and_thermal_drift(tolerance):
  basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
  cart = np.concatenate([
      basis + [i, j, k] for i in range(2) for j in range(2) for k in range(2)])
  length = (len(cart) * 4 * np.pi / (3 * .5)) ** (1 / 3)
  cart = cart * length / 2 + np.random.default_rng(42).uniform(
      -.07, .07, cart.shape)
  midpoint = (cart[0] + cart[1]) / 2
  direction = (cart[1] - cart[0]) / np.linalg.norm(cart[1] - cart[0])
  cart[0], cart[1] = midpoint - 1.0005 * direction, midpoint + 1.0005 * direction
  positions = jnp.asarray((cart / length) % 1)
  space_fns = space.periodic_general(jnp.eye(3) * length,
                                    fractional_coordinates=True)
  init, solve = sd_saddle.build_saddle_solve(
      space_fns, 1., 1., xi=1.2, P=8, Mgrid=24, gmres_tol=tolerance)
  state = init(positions)
  assert not bool(state.nf.neighbors.did_buffer_overflow)
  assert not bool(state.rpy.real.neighbors.did_buffer_overflow)
  prepared = solve.nf_apply.prepare(state.nf, positions)

  @jax.jit
  def response(key):
    forcing = jax.random.normal(key, (len(cart), 6))
    return solve(state, positions, force=forcing[:, :3],
                 torque=forcing[:, 3:], prepared_nf=prepared,
                 return_residual=True)

  @jax.jit
  def drift(key):
    return sd_brownian.implicit_drift(
        solve, state, positions, key, kT=1., prepared_nf=prepared,
        return_stresslet=True, return_residual=True, return_info=True)

  for key in jax.random.split(jax.random.PRNGKey(19), 3):
    *_, info = response(key)
    assert bool(info['converged'])
    assert float(info['rel_residual']) <= tolerance
    velocity, stresslet, info = drift(key)
    assert bool(info['converged'])
    assert float(info['response_rel_residual']) <= tolerance
    assert float(info['tangent_rel_residual']) <= tolerance
    assert np.all(np.isfinite(velocity)) and np.all(np.isfinite(stresslet))
