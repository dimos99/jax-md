"""Sparse IC(0) factors and physical-residual convergence contracts."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space
from jax_md.hydro import sd_saddle as sad, sd_ic0, sd_krylov
from jax_md.hydro import sd_preconditioners


@pytest.mark.parametrize('method', ['batched', 'incremental'])
def test_right_preconditioning_cannot_hide_residual(method):
  a = jnp.diag(jnp.array([1., 2., 7., 13.]))
  b = jnp.array([1., -2., 3., 4.])
  for scale in [1e-8, 1., 1e8]:
    fn = jax.jit(lambda b: sd_krylov.solve(
        lambda x: a@x, b, x0=jnp.zeros_like(b), tol=1e-8, atol=0.,
        restart=2, maxiter=100, M=lambda x: scale*x, solve_method=method))
    x, _ = fn(b)
    assert np.linalg.norm(a@x-b)/np.linalg.norm(b) <= 1e-8
    zero, _ = fn(jnp.zeros_like(b))
    np.testing.assert_array_equal(zero, 0.)


def test_residual_control_preserves_implicit_reverse_derivatives():
  matrix = jnp.array([[3.,1.],[0.,2.]])
  def response(a,b):
    return sd_krylov.solve(lambda x: a@x,b,x0=None,tol=1e-10,atol=0.,
        restart=2,maxiter=5,M=lambda x: x/jnp.diag(a))[0].sum()
  b = jnp.array([2.,4.])
  expected = jax.grad(lambda a,b: jnp.linalg.solve(a,b).sum(),argnums=(0,1))(matrix,b)
  actual = jax.jit(jax.grad(response,argnums=(0,1)))(matrix,b)
  for x,y in zip(actual,expected):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)


def test_sparse_factor_matches_host_reference_and_jitted_saddle():
  box = jnp.eye(3)*14.
  pos = jnp.array([[3.,3.,3.],[5.0001,3.,3.],
                   [4.,4.74,3.],[10.,10.,10.]])/14.
  init, solve = sad.build_saddle_solve(
      space.periodic_general(box, fractional_coordinates=True), 1., 1.,
      xi=.8, P=8, Mgrid=24, preconditioner='ic0_sparse', gmres_tol=1e-3)
  state = init(pos)
  prepared = jax.jit(lambda st,q: solve.prepare_preconditioner(st,q))(state,pos)
  reference = sad.build_ic0_from_state(state,1.,1.,r_p=2.1,zeta=solve.drag.rigid)
  rhs = jax.random.normal(jax.random.PRNGKey(3),(4,6))
  value = jax.jit(sd_ic0.solve)(prepared.ic0_factor,rhs)
  np.testing.assert_allclose(value,reference.solve(np.asarray(rhs).ravel()).reshape(4,6),
                             rtol=1e-10,atol=1e-10)
  transposed = jax.linear_transpose(
      lambda x: sd_ic0.solve(prepared.ic0_factor,x),rhs)(rhs)[0]
  np.testing.assert_allclose(transposed,value,rtol=1e-12,atol=1e-12)
  host_inverse = sd_preconditioners._make_ic0_schur_solve(reference)
  np.testing.assert_allclose(host_inverse(rhs),-value,rtol=1e-10,atol=1e-10)
  np.testing.assert_allclose(jax.linear_transpose(host_inverse,rhs)(rhs)[0],
                             -value,rtol=1e-10,atol=1e-10)
  @jax.jit
  def apply(st,q,p):
    result = solve(st,q,force=rhs[:,:3],torque=rhs[:,3:],prepared_nf=p,
                   return_residual=True)
    drift = solve.mobility_tangent(st,q,rhs,prepared_nf=p,return_residual=True)
    return result[-1],drift[-1]
  main,drift = apply(state,pos,prepared)
  assert bool(main['converged']) and bool(drift['converged'])


def test_min_gap_regularization_threshold_and_derivative(monkeypatch):
  from jax_md.hydro import sd_nearfield_table as table
  data = table.load_resistance_table()
  monkeypatch.setenv('JAX_MD_SD_MIN_GAP', '0.001')
  index = table._resolve_regularization_index(jnp.float64)
  threshold = float(data.dist[index])
  assert threshold - 2. >= 0.001
  assert float(data.dist[index-1]) - 2. < 0.001
  with monkeypatch.context() as unclamped:
    unclamped.setattr(table, 'REGULARIZATION_INDEX', 0)
    above = table.interpolate_scalars(jnp.asarray(threshold + 1e-4), 1.)
  monkeypatch.setattr(table, 'REGULARIZATION_INDEX', index)
  expected = data.vals[index]
  radii = jnp.array([1.99, 2., 2.000001, 2.0009, 2.001, threshold])
  actual = jax.jit(table.interpolate_scalars)(radii, 1.)
  np.testing.assert_allclose(actual,jnp.broadcast_to(expected,actual.shape),rtol=1e-12)
  np.testing.assert_allclose(table.interpolate_scalars(threshold+1e-4,1.),above,rtol=1e-12)
  derivative = jax.jacfwd(lambda r: table.interpolate_scalars(r,1.))(2.0002)
  np.testing.assert_array_equal(derivative,0.)


def test_sparse_ic0_jitted_brownian_step():
  from jax_md.hydro import sd_brownian
  box = jnp.eye(3)*12.
  pos = jnp.array([[.4,.5,.5],[.4+2.0001/12.,.5,.5]])
  init,step = sd_brownian.build_sd_brownian_step(
      space.periodic_general(box,fractional_coordinates=True),1.,1.,
      dt=1e-4,kT=1.,xi=1.,P=6,Mgrid=16,gmres_tol=1e-3,
      preconditioner='ic0_sparse',return_residual=True)
  q,stress,info = jax.jit(step)(init(pos),pos,jax.random.PRNGKey(17))
  assert np.all(np.isfinite(q)) and np.all(np.isfinite(stress))
  assert bool(info['converged'])
  assert bool(info['diagnostics']['accepted'])
