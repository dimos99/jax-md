"""Restarted flexible right-preconditioned GMRES for real-valued pytrees."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular
from jax_md.hydro import sd_solver_diagnostics as diagnostics


class _RestartState(NamedTuple):
  cycles: jax.Array
  x: jax.Array
  residual: jax.Array
  steps: jax.Array
  inner_iterations: jax.Array
  inner_failures: jax.Array
  inner_misses: jax.Array


class _ArnoldiState(NamedTuple):
  column: jax.Array
  V: jax.Array  # Orthonormal residual basis, including the next basis vector.
  Z: jax.Array  # Individually preconditioned basis vectors M_j(V[:, j]).
  H: jax.Array  # Hessenberg matrix after applying the Givens rotations.
  cosines: jax.Array
  sines: jax.Array
  projected_rhs: jax.Array
  broken: jax.Array
  inner_iterations: jax.Array
  inner_failures: jax.Array
  inner_misses: jax.Array


def _orthogonalize(V, w):
  """Two-pass Gram-Schmidt; unused columns of V are exactly zero."""
  h = V.T @ w
  w = w - V @ h
  correction = V.T @ w
  w = w - V @ correction
  return h + correction, w


def _apply_rotations(h, cosines, sines, count):
  """Apply the previously constructed plane rotations to one column."""
  def rotate(i, h):
    a, b = h[i], h[i + 1]
    return (h.at[i].set(cosines[i] * a + sines[i] * b)
             .at[i + 1].set(-sines[i] * a + cosines[i] * b))
  return jax.lax.fori_loop(0, count, rotate, h)


def solve(A, b, *, x0, tol, atol, restart, maxiter, M, early_exit=False):
  """Solve ``A x = b`` to ``||b - A x|| <= max(tol ||b||, atol)``.

  ``M`` applies the approximate inverse on the right and may differ between
  applications: ``Z[:, j] = M_j(V[:, j])`` is stored per basis vector instead
  of applying ``M`` to a combined correction. For a fixed linear ``M`` this is
  ordinary right-preconditioned GMRES. ``M`` may expose ``with_stats``,
  returning ``(result, inner_iterations, failed, missed)``: ``failed`` marks
  an application that broke down, ``missed`` one that ran cleanly but did not
  reach its own tolerance.

  Each of at most ``maxiter`` restart cycles builds up to ``restart`` Arnoldi
  vectors with two-pass Gram-Schmidt and solves the projected least-squares
  problem by incremental Givens rotations. Only the explicit physical
  residual, recomputed after every cycle, can accept the solution.

  ``early_exit`` chooses when a cycle stops:

  * ``False`` completes every cycle (stopping early only on breakdown). The
    solve then usually lands far below the target, and a cold and a
    warm-started solve of nearby systems run the same number of steps.
  * ``True`` leaves a cycle once the residual estimate falls below half the
    target, so the delivered residual is close to the requested one.

  Returns ``(x, info)``. ``info`` holds ``status`` (0 converged, 1 finite
  nonconvergence, -1 nonfinite residual), ``converged``,
  ``physical_converged`` (ignores inner failures), ``cycles``,
  ``outer_iterations`` (Arnoldi steps), ``inner_iterations``,
  ``inner_failures`` (preconditioner breakdowns), ``inner_tolerance_misses``,
  ``residual_norm`` and ``rhs_norm``. Implicit derivatives are supplied by
  :mod:`sd_krylov`, not by this iteration.

  A breakdown vetoes ``converged``. A tolerance miss does not: each ``Z``
  column is whatever the preconditioner returned, the correction is built
  from those columns, and the solution is accepted on ``b - A x`` alone, so
  an inexact application can slow the iteration but cannot make an accepted
  solution wrong. Misses are counted because many of them mean the inner
  tolerance or budget is not doing what was asked.
  """
  flat, unpack = ravel_pytree(b)
  if jnp.issubdtype(flat.dtype, jnp.complexfloating):
    raise ValueError('SD FGMRES supports real-valued systems only')
  n = flat.size
  restart = min(restart, n)
  apply = lambda v: ravel_pytree(A(unpack(v)))[0]
  def precondition(v):
    if getattr(M, 'with_stats', None) is not None:
      result, iterations, failed, missed = M.with_stats(unpack(v))
    else:
      result, iterations = M(unpack(v)), jnp.int32(0)
      failed = missed = jnp.bool_(False)
    return (ravel_pytree(result)[0], iterations,
            jnp.asarray(failed, jnp.int32), jnp.asarray(missed, jnp.int32))
  x = jnp.zeros_like(flat) if x0 is None else ravel_pytree(x0)[0]
  rhs_norm = jnp.linalg.norm(flat)
  target = jnp.maximum(tol * rhs_norm, atol)
  residual = flat - apply(x)
  initial = _RestartState(jnp.int32(0), x, residual, jnp.int32(0),
                          jnp.int32(0), jnp.int32(0), jnp.int32(0))
  eps = jnp.finfo(flat.dtype).eps

  def condition(state):
    norm = jnp.linalg.norm(state.residual)
    return (state.cycles < maxiter) & (norm > target) & jnp.isfinite(norm)

  def cycle(state):
    cycles, x, r, steps, inner, failures, misses = state
    beta = jnp.linalg.norm(r)
    V = jnp.zeros((n, restart + 1), flat.dtype).at[:, 0].set(r / beta)
    Z = jnp.zeros((n, restart), flat.dtype)
    H = jnp.zeros((restart + 1, restart), flat.dtype)
    cs = jnp.zeros(restart, flat.dtype)
    sn = jnp.zeros_like(cs)
    g = jnp.zeros(restart + 1, flat.dtype).at[0].set(beta)
    start = _ArnoldiState(jnp.int32(0), V, Z, H, cs, sn, g,
                          jnp.bool_(False), inner, failures, misses)

    def inner_condition(t):
      proceed = (t.column < restart) & ~t.broken
      if early_exit:
        # |projected_rhs[column]| is the residual norm of the current
        # least-squares solution; the factor 1/2 allows for Arnoldi roundoff.
        proceed &= jnp.abs(t.projected_rhs[t.column]) > .5 * target
      return proceed

    def arnoldi(t):
      j, V, Z, H, cs, sn, g, _, inner, failures, misses = t
      z, k, failed, missed = precondition(V[:, j])
      Z = Z.at[:, j].set(z)
      w = apply(z)
      original_norm = jnp.linalg.norm(w)
      h, w = _orthogonalize(V, w)
      hn = jnp.linalg.norm(w)
      broken = (hn <= eps * original_norm) | ~jnp.isfinite(hn)
      V = V.at[:, j + 1].set(jnp.where(
          broken, jnp.zeros_like(w), w / jnp.where(hn > 0, hn, 1.)))
      h = h.at[j + 1].set(hn)
      h = _apply_rotations(h, cs, sn, j)
      rho = jnp.hypot(h[j], h[j + 1])
      denominator = jnp.where(rho > 0, rho, 1.)
      c, s = h[j] / denominator, h[j + 1] / denominator
      cs, sn = cs.at[j].set(c), sn.at[j].set(s)
      h = h.at[j].set(denominator).at[j + 1].set(0.)
      H = H.at[:, j].set(h)
      a, b = g[j], g[j + 1]
      g = g.at[j].set(c * a + s * b).at[j + 1].set(-s * a + c * b)
      return _ArnoldiState(j + 1, V, Z, H, cs, sn, g, broken,
                            inner + k, failures + failed, misses + missed)
    j, V, Z, H, cs, sn, g, _, inner, failures, misses = jax.lax.while_loop(
        inner_condition, arnoldi, start)
    unused = jnp.arange(restart) >= j
    upper = H[:restart, :] + jnp.diag(unused.astype(flat.dtype))
    y = solve_triangular(upper, jnp.where(unused, 0., g[:restart]), lower=False)
    x = x + Z @ y
    return _RestartState(cycles + 1, x, flat - apply(x), steps + j, inner,
                         failures, misses)
  cycles, x, residual, steps, inner, failures, misses = jax.lax.while_loop(
      condition, cycle, initial)
  norm = jnp.linalg.norm(residual)
  physical_ok, accepted, status = diagnostics.convergence(
      norm, target, inner_failures=failures)
  return unpack(x), dict(status=status, cycles=cycles, outer_iterations=steps,
                         inner_iterations=inner, inner_failures=failures,
                         inner_tolerance_misses=misses,
                         physical_converged=physical_ok, converged=accepted,
                         residual_norm=norm, rhs_norm=rhs_norm)
