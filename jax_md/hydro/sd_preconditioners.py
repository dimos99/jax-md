"""Saddle preconditioners with explicit outer-solver capabilities.

Projector callbacks preserve the caller's physical coordinate conventions.
Adaptive inner CG advertises that it requires a flexible outer solver.
"""
from dataclasses import dataclass
import math
from typing import Any, Callable, NamedTuple, Optional, Tuple
import jax
import jax.numpy as jnp
import numpy as np
from jax_md.hydro import sd_ic0, sd_inner_cg
from jax_md.hydro import sd_nearfield
from jax_md.hydro.rpy_real_det_helpers import REAL_DTYPE

NAMES = ('cheb', 'diag', 'ic0', 'ic0_sparse', 'jacobi', 'cg')
FIXED_LINEAR_NAMES = tuple(name for name in NAMES if name != 'cg')


class SphereDrag(NamedTuple):
  """Inverse self mobility of one isolated sphere: the ``M^-1`` of the model.

  The preconditioner replaces the dense far-field mobility by its
  single-sphere diagonal.  Every entry carries its own power of the radius, so
  the model is dimensionally consistent for any ``a``.  Fiore & Swan (2019)
  write a single ``zeta I`` with ``zeta = 6 pi eta a`` (Eq. 2.11); their code
  (FSD ``Helper_Precondition.cu``, lengths in ``a``, drags in ``6 pi eta a``)
  adds 1 and 4/3 to the translation and rotation diagonals, which is
  ``rigid`` below.

  moment: ``(11,)`` diagonal of ``M^-1`` in the flat-11 moment layout
    (:func:`rpy_moments.grand_to_flat`): ``6 pi eta a`` on the force rows,
    ``4 pi eta a^3`` on the antisymmetric-couplet rows and
    ``(20/3) pi eta a^3`` on the symmetric-couplet rows.
  rigid: ``(6,)`` diagonal of ``B^T diag(moment) B``, the Stokes drag on
    ``[U | Omega]``: ``6 pi eta a`` and ``8 pi eta a^3`` (``B^T B = 2`` on the
    rotation rows, see ``sd_saddle.rot_embed``).

  Scalars are accepted for both fields (a uniform drag model).
  """
  moment: Any
  rigid: Any


def sphere_drag(a, eta):
  """:class:`SphereDrag` of a sphere of radius ``a`` in a fluid of viscosity ``eta``."""
  translation = 6.0 * math.pi * eta * a
  couplet = math.pi * eta * a ** 3
  moment = [translation] * 3 + [4.0 * couplet] * 3 + [20.0 / 3.0 * couplet] * 5
  rigid = [translation] * 3 + [8.0 * couplet] * 3
  return SphereDrag(np.asarray(moment, dtype=REAL_DTYPE),
                    np.asarray(rigid, dtype=REAL_DTYPE))


InverseAction = Callable[[Any], Any]
# (result, inner iterations, broke down, missed its tolerance)
InverseWithStats = Callable[
    [Any], Tuple[Any, jax.Array, jax.Array, jax.Array]]


@dataclass(frozen=True)
class PreparedPreconditioner:
  """Callable inverse action and capabilities; created outside Krylov loops.

  ``transpose_apply`` preconditions the adjoint physical solve. For adaptive
  CG it approximates the same symmetric block inverse; it is NOT the Jacobian
  transpose of the tolerance-stopped iteration.
  """
  apply: InverseAction
  is_fixed_linear: bool = True
  with_stats: Optional[InverseWithStats] = None
  transpose_apply: Optional[InverseAction] = None
  transpose_with_stats: Optional[InverseWithStats] = None

  def __call__(self, rhs):
    return self.apply(rhs)


def validate(name):
  if name not in NAMES:
    raise ValueError(f'preconditioner must be one of {NAMES}, got {name!r}')


def validate_inner_cg(tol, maxiter):
  """Check the inner-CG controls; return ``maxiter`` as an int or ``None``."""
  if not np.isfinite(tol) or not 0 < tol < 1:
    raise ValueError('inner_cg_tol must be finite and between zero and one')
  if maxiter is None:
    return None
  if int(maxiter) != maxiter or maxiter < 1:
    raise ValueError('inner_cg_maxiter must be a positive integer')
  return int(maxiter)


def prepare_data(name, prepared, positions, box, *, fractional, r_p, drag,
                 ic0_max_neighbors):
  """Attach the data ``'cg'`` / ``'ic0_sparse'`` need to ``prepared``.

  Both use the lubrication resistance truncated to pairs within ``r_p``
  (``sd_nearfield.close_pair_blocks_FU``): ``'cg'`` stores the blocks in
  ``prepared.cg_data``, ``'ic0_sparse'`` the factor of ``diag(drag.rigid)``
  plus those blocks in ``prepared.ic0_factor``. Other preconditioners, and
  data that is already attached, return ``prepared`` unchanged. The physical near-field blocks are
  never modified, and the attached data carries no gradient.

  The caller owns the configuration lifetime: discard the result after any
  position, box, or preconditioner-parameter change.
  """
  validate(name)
  needs_blocks = ((name == 'cg' and prepared.cg_data is None) or
                  (name == 'ic0_sparse' and prepared.ic0_factor is None))
  if not needs_blocks:
    return prepared
  blocks = jax.tree.map(jax.lax.stop_gradient, sd_nearfield.close_pair_blocks_FU(
      prepared, positions, box, r_p=r_p, fractional=fractional))
  if name == 'cg':
    return prepared._replace(cg_data=blocks)
  factor = sd_ic0.prepare(blocks, zeta=np.asarray(drag.rigid),
                          max_neighbors=ic0_max_neighbors)
  return prepared._replace(ic0_factor=factor)


def _schur_rhs(y1, y2, moment_drag, bt_apply):
  return y2 - bt_apply(moment_drag * y1)


def _reconstruct_blocks(y1, signed_schur_solution, moment_drag, b_apply):
  """Recover both saddle blocks from the negative Schur-complement solve."""
  z2 = signed_schur_solution
  return moment_drag * (y1 - b_apply(z2)), z2


def _block_ldl_pinv(moment_drag, schur_solve, *, b_apply, bt_apply):
  """Block-LDL preconditioner apply for the saddle matrix, given a Schur solve.

  Exact block-LDL inverse of A = [[M, B], [Bᵀ, -R^nf_FU]] (Fiore & Swan 2019,
  Eqs. 2.10-2.13) with ``M^-1 ~ D = diag(moment_drag)`` and (negative) Schur
  ``S = -(R^nf_FU + Bᵀ M^-1 B) ~ -S~``:
    t2 = y2 - Bᵀ D y1              (note the drag on y1)
    z2 = S^-1 t2 = schur_solve(t2)   (the SIGNED approximate Schur inverse)
    z1 = D y1 - D B z2
  Dropping the drag factors or the Schur sign leaves sigma(P A) on both
  sides of zero and roughly doubles the GMRES iteration count.

  ``schur_solve``: ``t2 (N,6) -> z2 (N,6)`` applying ``-S~^-1`` for the
  chosen Schur approximation ``S~`` (the bare drag ``Z = Bᵀ D B`` for
  ``'jacobi'``, or ``Z`` plus a diagonal, polynomial, IC(0) or CG treatment of
  the lubrication); for the fixed preconditioners it must be a fixed LINEAR
  map, so that the block apply is one and can be transposed for the adjoint
  solve.
  """
  def apply_pinv(x):
    y1, y2 = x                       # y1 (N,11) moment, y2 (N,6) FU
    t2 = _schur_rhs(y1, y2, moment_drag, bt_apply)
    z2 = schur_solve(t2)             # S^-1 t2
    return _reconstruct_blocks(y1, z2, moment_drag, b_apply)
  return apply_pinv


CHEB_BOUNDS = ('gershgorin', 'block_gershgorin')


def _cheb_bounds(diag_S, upper, *, drag):
  """(lo, hi) enclosing the spectrum of H = D^{-1/2} S~ D^{-1/2}, D = diag_S.

  ``S~ = Z + R^nf_FU`` with the rigid-body drag ``Z = diag(drag)`` (``(6,)``
  per particle, or a scalar).

  lo: min(drag / diag_S), a lower bound because R^nf_FU >= 0
      (``x^T H x >= sum_i (Z_i / D_i) x_i^2``).  It need not be tight or
      certified for stability: on ``(0, lo)`` the residual polynomial stays in
      (0, 1), so a wrong ``lo`` only weakens the approximation.
  hi: the CERTIFIED upper bound ``upper()`` (row-sum Gershgorin, optionally
      min'd with block Gershgorin; see ``sd_nearfield.prepared_cheb_upper_FU``).
      ``hi`` is the stability-critical end: above it the residual polynomial
      grows like a Chebyshev polynomial outside [-1, 1], so an underestimate
      amplifies the missed modes.  A power-iteration estimate (Rayleigh
      quotient with a safety factor) does exactly that on near-contact pairs
      whose dominant mode the start vector misses.
  """
  lo = jnp.min(drag / diag_S)
  hi = jnp.maximum(upper(), lo * (1.0 + 1e-6))
  return lo, hi


def _make_cheb_schur_solve(diag_S, stil, lo, hi, degree):
  """Jacobi-scaled degree-``degree`` Chebyshev approximation of S~^-1.

  ``S~ = Z + R^nf_FU`` (SPD), applied matrix-free as ``stil(v)``.  All
  applies are near-field (no FFTs) so the per-GMRES-iteration cost is small;
  the win is fewer (expensive) GMRES iterations.  The spectral bounds
  ``(lo, hi)`` of the Jacobi-scaled operator are computed ONCE per solve
  (independent of the RHS), so the returned map is a fixed LINEAR operator.
  Returns the POSITIVE solve ``t2 -> ~S~^-1 t2`` (the
  caller wires the Schur sign).

  The recurrence uses ``beta = (delta alpha / 2)^2`` on EVERY update.  Its
  residual polynomial is the second-kind ratio

    ``r_m(t) = U_m((theta - t)/delta) / U_m(theta/delta)``,

  not the first-kind minimax polynomial ``T_m(...)/T_m(...)`` of Saad (2003),
  Alg. 12.1, which the same loop produces with ``beta_1 = (delta alpha_0)^2 / 2``
  on the first update.  The second kind is intentional:

  * Safety is the same.  ``|U_m| <= m + 1 < U_m(theta/delta)`` on [-1, 1], so
    ``|r_m| < 1`` on ``[lo, hi]`` and ``0 < r_m < 1`` on ``(0, lo)``: with a
    certified ``hi`` the map is symmetric positive definite.
  * Near-contact pairs make ``kappa = hi/lo`` 1e3-1e7 on real suspensions.
    There the minimax polynomial equioscillates at ``+-1/T_m(theta/delta)``
    (0.95 at ``kappa = 2e4``, ``m = 24``) across the WHOLE interval, which
    spreads the bulk of the preconditioned spectrum over (0, 2).  ``r_m``
    above stays below 0.09 on the central 90% of the interval for any
    ``kappa`` and reaches its bound only at the two ends, so the bulk stays
    clustered at 1 and only the few modes near ``lo`` are left to GMRES.
  """
  theta = 0.5 * (hi + lo)
  delta = 0.5 * (hi - lo)

  def schur_solve(t2):
    # Preconditioned Chebyshev iteration for S~ y = t2 with D = diag_S as the
    # inner Jacobi preconditioner.  Returns y ~ S~^-1 t2.
    y = jnp.zeros_like(t2)
    r = t2
    p = jnp.zeros_like(t2)
    alpha = 1.0 / theta
    for i in range(degree):
      z = r / diag_S
      if i == 0:
        p = z
        alpha = 1.0 / theta
      else:
        beta = (delta * alpha * 0.5) ** 2
        alpha = 1.0 / (theta - beta / alpha)
        p = z + beta * p
      y = y + alpha * p
      r = r - alpha * stil(p)
    return y

  return schur_solve


def _make_ic0_schur_solve(ic0):
  """Signed Schur solve from the host RCM + incomplete-Cholesky factor.

  ``ic0.solve`` applies ``S~^-1`` with ``S~ = Z + R~^nf_FU`` (positive
  definite); the true Schur is ``S = -S~``, so ``z2 = S^-1 t2 =
  -ic0.solve(t2)``.  The host solve is bridged into the traced GMRES via
  ``jax.pure_callback``.
  """
  from jax.experimental.sparse import BCOO
  lower = BCOO.from_scipy_sparse(ic0.L)
  permutation = jnp.asarray(ic0.perm)

  def matvec(v):
    result = lower @ (lower.T @ v[permutation])
    return jnp.zeros_like(v).at[permutation].set(result, unique_indices=True)

  def _host_solve(v):
    return np.asarray(ic0.solve(np.asarray(v, dtype=np.float64)),
                      dtype=np.float64)

  def schur_solve(t2):
    flat = t2.reshape(-1)
    def callback_solve(_, rhs):
      return jax.pure_callback(
          _host_solve, jax.ShapeDtypeStruct(flat.shape, REAL_DTYPE), rhs)
    z2flat = jax.lax.custom_linear_solve(
        matvec, flat, solve=callback_solve, symmetric=True)
    return -z2flat.reshape(t2.shape)

  return schur_solve


def build(name, *, drag, b_apply, bt_apply, rnf=None, diagonal=None,
          factor=None, host_factor=None, zero_nearfield=False, cheb_degree=24,
          cheb_upper=None, close_rnf=None,
          inner_cg_tol=1e-3, inner_cg_maxiter=None):
  """Return a fixed-configuration approximate inverse on two saddle blocks.

  ``drag`` is the :class:`SphereDrag` model of ``M^-1``: ``drag.moment``
  scales the moment block and ``Z = diag(drag.rigid)`` is the lubrication-free
  Schur approximation every method starts from.

  Near-field callbacks are evaluated only for the selected method. Prepared
  factors must match the configuration; this function does not update geometry.
  ``cheb_upper`` (``'cheb'`` only) is a zero-argument callback returning a
  certified upper bound on ``lambda_max(D^-1/2 (Z + rnf) D^-1/2)`` for the
  SAME operator ``rnf`` applies.
  """
  validate(name)
  moment, rigid = drag
  if zero_nearfield or name == 'jacobi':
    schur = lambda rhs: -rhs / rigid
  elif name == 'cg':
    if close_rnf is None:
      raise ValueError('cg requires a prepared close-pair operator')
    inner_cg_maxiter = validate_inner_cg(inner_cg_tol, inner_cg_maxiter)
    def with_stats(y):
      y1, y2 = y
      rhs = _schur_rhs(y1, y2, moment, bt_apply)
      maximum = 10 * rhs.size if inner_cg_maxiter is None else inner_cg_maxiter
      q, iterations, failed, missed = sd_inner_cg.solve(
          lambda v: rigid * v + close_rnf(v), rhs,
          tol=inner_cg_tol, maxiter=maximum)
      result = _reconstruct_blocks(y1, -q, moment, b_apply)
      return result, iterations, failed, missed
    inverse = lambda y: with_stats(y)[0]
    return PreparedPreconditioner(inverse, is_fixed_linear=False,
                                  with_stats=with_stats, transpose_apply=inverse,
                                  transpose_with_stats=with_stats)
  elif name == 'ic0_sparse':
    if factor is None:
      raise ValueError('ic0_sparse requires a prepared factor')
    schur = lambda rhs: -sd_ic0.solve(factor, rhs)
  elif name == 'ic0':
    if host_factor is None:
      raise ValueError('ic0 requires a host factor')
    schur = _make_ic0_schur_solve(host_factor)
  else:
    if diagonal is None or (name == 'cheb' and (rnf is None or
                                                cheb_upper is None)):
      raise ValueError(f'{name} requires near-field operator data')
    diag_S = rigid + diagonal()
    if name == 'diag':
      schur = lambda rhs: -rhs / diag_S
    else:
      def stil(v):
        return rigid * v + rnf(v)
      lo, hi = _cheb_bounds(diag_S, cheb_upper, drag=rigid)
      inverse = _make_cheb_schur_solve(diag_S, stil, lo, hi, cheb_degree)
      schur = lambda rhs: -inverse(rhs)
  return PreparedPreconditioner(
      _block_ldl_pinv(moment, schur, b_apply=b_apply, bt_apply=bt_apply))
