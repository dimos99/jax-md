"""Shared physical-residual verdicts for SD iterative solvers.

These helpers inspect residual norms the solver has already computed; they
never apply the physical operator or a preconditioner. Iteration budgets and
stopping rules remain the responsibility of the numerical solver.
"""
import jax.numpy as jnp


def convergence(error, target, *, inner_failures=0):
  """Return physical convergence, accepted convergence, and common status.

  ``error`` is the norm of the physical residual ``b - A x`` and ``target``
  the absolute norm it must not exceed. ``inner_failures`` counts
  preconditioner applications that broke down; applications that merely
  missed their own tolerance are not failures and do not belong here. Status
  is 0 on success, 1 on finite nonconvergence (including inner failures), and
  -1 on a nonfinite physical residual.
  """
  physical = jnp.isfinite(error) & (error <= target)
  accepted = physical & (inner_failures == 0)
  status = jnp.where(~jnp.isfinite(error), -1, jnp.where(accepted, 0, 1))
  return physical, accepted, status


def relative_residual(error, rhs_norm):
  """``error / rhs_norm``, finite for a zero right-hand side in any precision."""
  error = jnp.asarray(error)
  return error / jnp.maximum(rhs_norm, jnp.finfo(error.dtype).tiny)
