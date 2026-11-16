"""Residual-controlled right-preconditioned saddle solves with implicit derivatives."""
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax_md.hydro import sd_fgmres
from jax_md.hydro.sd_preconditioners import PreparedPreconditioner

SOLVE_METHODS = ('batched', 'incremental')


def validate_solve_method(solve_method):
  if solve_method not in SOLVE_METHODS:
    raise ValueError(
        "gmres_solve_method must be 'batched' or 'incremental', got %r"
        % (solve_method,))


def _flatten_preconditioner(inverse, unpack, *, is_fixed_linear, stats=None):
  """Wrap a block-vector inverse action so it acts on flat vectors."""
  def apply(v):
    return ravel_pytree(inverse(unpack(v)))[0]
  stats = getattr(inverse, 'with_stats', None) if stats is None else stats
  if stats is None:
    return PreparedPreconditioner(apply, is_fixed_linear=is_fixed_linear)
  def flat_stats(v):
    result, iterations, failed, missed = stats(unpack(v))
    return ravel_pytree(result)[0], iterations, failed, missed
  return PreparedPreconditioner(apply, is_fixed_linear=is_fixed_linear,
                                with_stats=flat_stats)


def solve(A, b, *, x0, tol, atol, restart, maxiter, M, solve_method='batched'):
  """Solve ``A x = b`` by flexible GMRES; derivatives are implicit.

  ``A`` and ``M`` act on the pytree structure of ``b``. ``M`` applies the
  approximate inverse on the right, so the stopping rule
  ``||b - A x|| <= max(tol ||b||, atol)`` is on the physical residual and
  does not depend on the scale of ``M``. A plain callable is taken to be a
  fixed linear map; an adaptive ``M`` (``is_fixed_linear=False``) must supply
  ``transpose_apply`` for the adjoint solve.

  ``solve_method`` sets the stopping behaviour inside a restart cycle (see
  :func:`sd_fgmres.solve`): ``'batched'`` completes every cycle,
  ``'incremental'`` leaves it once the residual estimate meets the target.

  Returns ``(x, info)`` with the diagnostics of :func:`sd_fgmres.solve`.
  Reverse- and forward-mode derivatives solve the physical linear system
  (``jax.lax.custom_linear_solve``); they do not differentiate the iteration
  or the preconditioner. A failed adjoint solve returns NaN, because its
  diagnostics cannot reach the caller.
  """
  if restart < 1 or maxiter < 1:
    raise ValueError('restart and maxiter must be positive')
  validate_solve_method(solve_method)
  fixed = getattr(M, 'is_fixed_linear', True)
  if fixed:
    zero = jax.tree.map(jnp.zeros_like, b)
    transpose = lambda y: jax.linear_transpose(M, zero)(y)[0]
    transpose_stats = None
  else:
    transpose = getattr(M, 'transpose_apply', None)
    if transpose is None:
      raise ValueError('adaptive preconditioner requires transpose_apply')
    transpose_stats = getattr(M, 'transpose_with_stats', None)

  flat, unpack = ravel_pytree(b)
  flat_M = _flatten_preconditioner(M, unpack, is_fixed_linear=fixed)
  flat_transpose = _flatten_preconditioner(
      transpose, unpack, is_fixed_linear=fixed, stats=transpose_stats)
  flat_x0 = None if x0 is None else ravel_pytree(x0)[0]
  options = dict(tol=tol, atol=atol, restart=restart, maxiter=maxiter,
                 early_exit=solve_method == 'incremental')

  def solve_primal(op, rhs):
    return sd_fgmres.solve(op, rhs, x0=flat_x0, M=flat_M, **options)

  def solve_transpose(op, rhs):
    # The transpose preconditioner approximates the inverse of A^T; it is not
    # the derivative of an adaptive M.
    result, info = sd_fgmres.solve(
        op, rhs, x0=None, M=flat_transpose, **options)
    return jnp.where(info['converged'], result, jnp.nan), info

  # A single flat array at the implicit boundary also materializes zero
  # cotangents when a caller observes only one of the physical blocks.
  x, info = jax.lax.custom_linear_solve(
      lambda v: ravel_pytree(A(unpack(v)))[0], flat,
      solve=solve_primal, transpose_solve=solve_transpose, has_aux=True)
  return unpack(x), info
