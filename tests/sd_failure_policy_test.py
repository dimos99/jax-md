"""Failure reporting and atomic SD state updates, including jitted scans."""

from typing import NamedTuple

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jax_md import dataclasses, partition, simulate, space  # noqa: E402
from jax_md.hydro import sd_brownian as sdb  # noqa: E402


class Neighbors(NamedTuple):
  did_buffer_overflow: object


class Real(NamedTuple):
  neighbors: object
  box_matrix: object


class RPY(NamedTuple):
  real: object


class State(NamedTuple):
  rpy: object
  nf: object


def _state(real_overflow=False, near_overflow=False):
  # Real neighbor lists expose an integer bit mask, not a bool scalar.
  return State(RPY(Real(Neighbors(jnp.asarray(real_overflow, jnp.uint8)),
                         jnp.eye(3) * 12)),
               Real(Neighbors(jnp.asarray(near_overflow, jnp.uint8)),
                    jnp.eye(3) * 12))


@pytest.mark.parametrize('bit', range(7))
def test_independent_failure_reasons(bit):
  main = dict(converged=jnp.asarray(bit != 2), rel_residual=jnp.asarray(0.0))
  drift = dict(converged=jnp.asarray(bit != 3))
  far = dict(real_sqrt_converged=jnp.asarray(bit != 0),
             real_sqrt_rel_change=jnp.asarray(0.02),
             real_sqrt_iters=jnp.asarray(4, jnp.int32))
  near = dict(converged=jnp.asarray(bit != 1), rel_change=jnp.asarray(0.0),
              iters=jnp.asarray(0, jnp.int32))
  run = jax.jit(lambda state, next_state: sdb._step_diagnostics(
      main, drift, far, near, state, next_state, jnp.asarray(bit != 6),
      thermal=True))
  for before in (False, True):
    bad = _state(bit == 4, bit == 5)
    d = run(bad if before else _state(), _state() if before else bad)
    assert int(d['failure_code']) == 1 << bit
    assert bool(d['halted'])
    assert not bool(d['accepted'])
    assert int(d['far_field_iters']) == 4


@pytest.mark.parametrize('sheared', [False, True])
def test_public_atomic_failure_and_scan(monkeypatch, sheared):
  """Inject a failed proposal to isolate wrapper rollback from solver details."""
  def builder(*args, **kwargs):
    def step(state, q, key, **kw):
      d = sdb.initial_step_diagnostics()
      d.update(attempted=jnp.asarray(True), failed=jnp.asarray(True),
               ever_failed=jnp.asarray(True), halted=jnp.asarray(True),
               accepted=jnp.asarray(False),
               failure_code=jnp.asarray(1, jnp.int32))
      stress = jnp.ones((q.shape[0], 5))
      return q + 0.1, stress, dict(
          next_state=_state(True, True), diagnostics=d,
          x0=(jnp.ones((q.shape[0], 11)), jnp.ones((q.shape[0], 6))),
          S5_main=stress, S5_drift=stress * 0, Omega_inf=jnp.ones((q.shape[0], 3)))
    return lambda q, **kw: _state(), step

  monkeypatch.setattr(sdb, 'build_sd_brownian_step', builder)
  common = dict(a=1., eta=1., xi=1., tol=None, P=6, Mgrid=12)
  energy = lambda q, **kw: jnp.sum(q * 0)
  if sheared:
    init, apply = simulate.sd_with_shear(
        space.shearing(jnp.eye(3) * 12), energy, dt=0.1, kT=1.,
        shear_vector_schedule=lambda t: (0.49 + t, t * 0, t * 0), **common)
  else:
    init, apply = simulate.sd(space.periodic_general(jnp.eye(3) * 12),
                              energy, dt=0.1, kT=1., **common)
  initial = init(jax.random.PRNGKey(1), jnp.array([[0.4, 0.5, 0.5]]))
  result = jax.jit(apply)(initial)
  assert bool(result.diagnostics['ever_failed'])
  assert int(result.diagnostics['failure_code']) == 1
  physical = dataclasses.replace(result, diagnostics=initial.diagnostics)
  for old, new in zip(jax.tree.leaves(initial), jax.tree.leaves(physical)):
    np.testing.assert_array_equal(old, new)
  last, _ = jax.jit(lambda s: jax.lax.scan(
      lambda carry, _: (apply(carry), None), s, None, length=3))(result)
  assert int(last.step) == 0
  assert bool(last.diagnostics['ever_failed'])


@pytest.mark.parametrize('cause', ['far', 'main', 'rfd'])
def test_actual_underbudget_step_halts(cause):
  positions = jnp.array([[0.4, 0.5, 0.5], [0.585, 0.5, 0.5]])
  kwargs = dict(xi=1., P=6, Mgrid=12, mr_iters=30, gmres_tol=1e-6,
                gmres_restart=30, gmres_maxiter=4, drift_method='none')
  if cause == 'far':
    kwargs['mr_iters'] = 1
  elif cause == 'main':
    kwargs.update(gmres_restart=1, gmres_maxiter=1)
  else:
    kwargs.update(drift_method='rfd', rfd_gmres_restart=1, rfd_gmres_maxiter=1)
  init, step = sdb.build_sd_brownian_step(
      space.periodic_general(jnp.eye(3) * 12), 1., 1., 1e-3, 1., **kwargs)
  state = init(positions)
  q, _, info = step(state, positions, jax.random.PRNGKey(6))
  diagnostics = info['diagnostics']
  bit = {'far': 1, 'main': 4, 'rfd': 8}[cause]
  assert int(diagnostics['failure_code']) & bit
  assert not bool(diagnostics['accepted'])
  np.testing.assert_array_equal(q, positions)
  assert info['proposed_positions'].shape == positions.shape
  for old, new in zip(jax.tree.leaves(state), jax.tree.leaves(info['next_state'])):
    np.testing.assert_array_equal(old, new)
  assert int(info['far_field']['real_sqrt_iters']) >= 1


@pytest.mark.parametrize('policy', ['continue', 'retry', 'halt'])
def test_no_failure_policy_bypass(policy):
  with pytest.raises(ValueError, match='failure_policy'):
    sdb.build_sd_brownian_step(
        space.periodic_general(jnp.eye(3) * 12), 1., 1., 1e-3, 1.,
        failure_policy=policy)


@pytest.mark.parametrize('sheared', [False, True])
def test_actual_public_failure_is_latched(sheared):
  common = dict(a=1., eta=1., xi=1., tol=None, P=6, Mgrid=12,
                mr_iters=1, drift_method='none')
  energy = lambda q, **kw: jnp.sum(q * 0)
  if sheared:
    init, apply = simulate.sd_with_shear(
        space.shearing(jnp.eye(3) * 12), energy, dt=1e-3, kT=1.,
        shear_vector_schedule=lambda t: (0.4999 + t, t * 0, t * 0), **common)
  else:
    init, apply = simulate.sd(space.periodic_general(jnp.eye(3) * 12),
                              energy, dt=1e-3, kT=1., **common)
  initial = init(jax.random.PRNGKey(6),
                 jnp.array([[0.4, 0.5, 0.5], [0.585, 0.5, 0.5]]))
  # First apply must work under jit, without a preliminary eager step.
  failed = jax.jit(apply)(initial)
  assert int(failed.diagnostics['failure_code']) & 1
  assert bool(failed.diagnostics['halted'])
  for old, new in zip(jax.tree.leaves(initial), jax.tree.leaves(
      dataclasses.replace(failed, diagnostics=initial.diagnostics))):
    np.testing.assert_array_equal(old, new)
  final, _ = jax.jit(lambda s: jax.lax.scan(
      lambda carry, _: (apply(carry), None), s, None, length=2))(failed)
  for old, new in zip(jax.tree.leaves(failed), jax.tree.leaves(final)):
    np.testing.assert_array_equal(old, new)


def test_actual_overflow_nonfinite_and_mandatory_residuals():
  positions = jnp.array([[0.4, 0.5, 0.5], [0.585, 0.5, 0.5]])
  init, step = sdb.build_sd_brownian_step(
      space.periodic_general(jnp.eye(3) * 12), 1., 1., 1e-3, 0.,
      xi=1., P=6, Mgrid=12, mr_iters=1, drift_method='none',
      return_residual=False)
  state = init(positions)
  key = jax.random.PRNGKey(6)
  force = jnp.ones((2, 3))
  moved, _, good = step(state, positions, key, force=force)
  assert bool(good['diagnostics']['accepted'])
  assert bool(good['diagnostics']['residuals_checked'])
  assert np.isfinite(float(good['diagnostics']['main_rel_residual']))
  assert not np.array_equal(moved, positions)
  np.testing.assert_array_equal(moved, good['proposed_positions'])

  # Inject real partition error masks without changing any matrix coefficients.
  def overflow(component):
    neighbors = component.neighbors
    neighbors = dataclasses.replace(neighbors, error=neighbors.error.update(
        partition.PartitionErrorCode.CELL_LIST_OVERFLOW, jnp.asarray(True)))
    return dataclasses.replace(component, neighbors=neighbors)

  bad_states = [
      (dataclasses.replace(state, nf=overflow(state.nf)), 32),
      (dataclasses.replace(state, rpy=dataclasses.replace(
          state.rpy, real=overflow(state.rpy.real))), 16)]
  for bad, bit in bad_states:
    q, _, info = step(bad, positions, key, force=force)
    assert int(info['diagnostics']['failure_code']) & bit
    np.testing.assert_array_equal(q, positions)
  q, _, info = step(state, positions, key, force=force * jnp.nan)
  assert int(info['diagnostics']['failure_code']) & 64
  np.testing.assert_array_equal(q, positions)


@pytest.mark.parametrize('temperature', [0., 1.])
def test_healthy_public_scan(temperature):
  init, apply = simulate.sd(
      space.periodic_general(jnp.eye(3) * 12),
      lambda q, **kw: jnp.sum(q * 0), dt=1e-3, kT=temperature,
      a=1., eta=1., xi=1., tol=None, P=6, Mgrid=12, mr_iters=30,
      gmres_tol=1e-5, gmres_restart=30, gmres_maxiter=4)
  initial = init(jax.random.PRNGKey(4),
                 jnp.array([[0.4, 0.5, 0.5], [0.585, 0.5, 0.5]]))
  final, accepted = jax.jit(lambda s: jax.lax.scan(
      lambda carry, _: (apply(carry), carry.diagnostics['halted']),
      s, None, length=2))(initial)
  assert not np.any(accepted)
  assert int(final.step) == 2
  assert float(final.time) == pytest.approx(0.002)
  assert bool(final.diagnostics['accepted'])
  assert not bool(final.diagnostics['ever_failed'])
  assert int(final.diagnostics['failure_code']) == 0
  assert bool(final.diagnostics['residuals_checked'])
