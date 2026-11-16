"""Residual-checked conjugate gradients for the adaptive Schur preconditioner."""
import jax
import jax.numpy as jnp


def solve(operator, rhs, *, tol, maxiter):
  """CG from zero; return ``(solution, iterations, failed, missed)``.

  ``failed`` reports a breakdown: nonpositive curvature or nonfinite
  arithmetic stopped the iteration, so the operator is not symmetric positive
  definite on the Krylov space that was explored. ``missed`` reports a clean
  iteration whose final explicit residual is above ``tol ||rhs||``: either
  the budget ran out, or the recurrence residual met the target while the
  explicit one did not (in float32 it can sit a few per cent above the target
  after a few hundred iterations). The two flags are mutually exclusive.

  A miss leaves a usable, less accurate preconditioner application; flexible
  GMRES verifies its own solution on the physical residual. A breakdown means
  the model operator is not what the method assumes. This adaptive operation
  is not a fixed linear preconditioner.
  """
  dot = lambda x, y: jnp.vdot(x, y).real
  rr = dot(rhs, rhs)
  target = tol * tol * rr
  initial = (jnp.int32(0), jnp.zeros_like(rhs), rhs, rhs, rr, jnp.bool_(False))

  def condition(state):
    k, _, _, _, norm2, failed = state
    return (k < maxiter) & (norm2 > target) & ~failed

  def body(state):
    k, x, r, p, old_rr, _ = state
    ap = operator(p)
    curvature = dot(p, ap)
    valid = (curvature > 0) & jnp.isfinite(curvature)
    alpha = jnp.where(valid, old_rr / jnp.where(valid, curvature, 1.), 0.)
    next_x = x + alpha * p
    next_r = r - alpha * ap
    next_rr = dot(next_r, next_r)
    valid = valid & jnp.isfinite(next_rr) & jnp.all(jnp.isfinite(next_x))
    p = next_r + (next_rr / jnp.where(old_rr > 0, old_rr, 1.)) * p
    return (k + 1, jnp.where(valid, next_x, x), next_r, p, next_rr, ~valid)

  k, x, _, _, _, failed = jax.lax.while_loop(condition, body, initial)
  residual = rhs - operator(x)
  error = dot(residual, residual)
  failed = failed | ~jnp.isfinite(error)
  missed = ~failed & (error > target)
  return x, k, failed, missed
