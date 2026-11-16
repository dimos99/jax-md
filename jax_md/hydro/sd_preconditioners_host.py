"""Host reference assembly, RCM ordering, and relaxed IC(0) factorization."""
import math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import spsolve_triangular
import jax.numpy as jnp
from jax_md.hydro import sd_nearfield_table as nf_table
from jax_md.hydro.sd_nearfield import _build_pair_operators


class _ICholFailure(Exception):
  """Raised when IC(0) hits a non-positive pivot (triggers relaxation)."""


def _min_image_cart(cart, box):
  """All pairwise minimum-image displacements; ``out[i,j] = r_j - r_i`` (i->j)."""
  inv = np.linalg.inv(box)
  frac = cart @ inv.T
  d = frac[None, :, :] - frac[:, None, :]      # (N,N,3) fractional j - i
  d -= np.round(d)
  return d @ box.T                              # cartesian (N,N,3)


def assemble_stilde(cart, box, a, eta, r_p, zeta, *, min_gap=None):
  """Truncated approximate Schur ``S~ = Z + R~^nf_FU`` as a scipy CSR.

  ``R~^nf_FU`` is the 6N x 6N near-field FU resistance restricted to pairs within
  ``r_p`` (default 2.1a, <=12 neighbours).  Built on host from the same per-pair
  operators the matrix-free near-field uses, so the truncation is consistent.
  ``Z = diag(zeta)`` per particle: ``zeta`` is a scalar or the ``(6,)``
  rigid-body drag (``sd_preconditioners.SphereDrag.rigid``).
  """
  cart = np.asarray(cart, dtype=np.float64)
  box = np.asarray(box, dtype=np.float64)
  N = cart.shape[0]
  disp = _min_image_cart(cart, box)            # (N,N,3)
  r2 = np.sum(disp * disp, axis=-1)
  blocks = {}                                   # (i,j) -> 6x6
  diag = np.zeros((N, 6, 6))
  drag = np.diag(np.broadcast_to(np.asarray(zeta, dtype=np.float64), (6,)))
  r_p2 = float(r_p) ** 2
  for i in range(N):
    js = np.where((r2[i] < r_p2) & (r2[i] > 1e-12))[0]
    if js.size == 0:
      continue
    rij = disp[i, js]                           # (k,3) i->j
    r = np.sqrt(r2[i, js])
    rhat = rij / r[:, None]
    scal = np.asarray(nf_table.interpolate_scalars(
        jnp.asarray(r), a, min_gap=min_gap))
    R_self, R_cross = _build_pair_operators(
        jnp.asarray(rhat), jnp.asarray(scal), a, eta)
    R_self = np.asarray(R_self)[:, :6, :6]
    R_cross = np.asarray(R_cross)[:, :6, :6]
    diag[i] += R_self.sum(axis=0)
    for k, j in enumerate(js):
      blocks[(i, int(j))] = blocks.get((i, int(j)), np.zeros((6, 6))) + R_cross[k]
  for i in range(N):
    blocks[(i, i)] = diag[i] + drag

  rows, cols, vals = [], [], []
  for (i, j), blk in blocks.items():
    base_i, base_j = 6 * i, 6 * j
    for r_ in range(6):
      for c_ in range(6):
        v = blk[r_, c_]
        if v != 0.0:
          rows.append(base_i + r_)
          cols.append(base_j + c_)
          vals.append(v)
  S = sp.csr_matrix((vals, (rows, cols)), shape=(6 * N, 6 * N))
  return 0.5 * (S + S.T)                        # symmetrize tiny asymmetries


def nearfield_FU_diagonal(cart, box, a, eta, r_lub, *, min_gap=None):
  """Per-DOF diagonal of the *full* ``R^nf_FU`` and the neighborless mask.

  Returns ``(diag6 (N,6), has_neighbor (N,) bool)``: the six diagonal entries
  of each particle's ``6x6`` FU self block, and whether the particle has any
  neighbor within ``r_lub``.  Host reference for the on-device diagonal used
  by the ``'diag'`` preconditioner and the Lanczos near-field Brownian sampler
  (diagonal scaling ``D``, neighborless projector ``Proj`` and conditioning
  shift ``Shift_nn``).

  Shares the cutoff membership (strict ``r2 < r_lub^2``) and the
  ``interpolate_scalars`` + ``_build_pair_operators`` path with the matrix-free
  matvec (``sd_nearfield._core``), so "my diagonal is exactly zero" agrees with
  "I do not contribute" bit-for-bit at the cutoff.  This is why ``Proj`` zeros
  exactly the rows that vanish in the operator -- no covariance error at ``r_lub``.
  """
  cart = np.asarray(cart, dtype=np.float64)
  box = np.asarray(box, dtype=np.float64)
  N = cart.shape[0]
  disp = _min_image_cart(cart, box)             # (N,N,3), out[i,j] = r_j - r_i
  r2 = np.sum(disp * disp, axis=-1)
  r_lub2 = float(r_lub) ** 2
  diag6 = np.zeros((N, 6))
  has_neighbor = np.zeros((N,), dtype=bool)
  for i in range(N):
    js = np.where((r2[i] < r_lub2) & (r2[i] > 1e-12))[0]
    if js.size == 0:
      continue
    has_neighbor[i] = True
    rij = disp[i, js]                            # (k,3) i->j
    r = np.sqrt(r2[i, js])
    rhat = rij / r[:, None]
    scal = np.asarray(nf_table.interpolate_scalars(
        jnp.asarray(r), a, min_gap=min_gap))
    R_self, _ = _build_pair_operators(
        jnp.asarray(rhat), jnp.asarray(scal), a, eta)
    self_block = np.asarray(R_self)[:, :6, :6].sum(axis=0)   # (6,6)
    diag6[i] = np.diag(self_block)
  return diag6, has_neighbor


def _ic0(A_csc, relax=0.0):
  """Incomplete Cholesky, zero fill-in, of SPD ``A`` (lower factor ``L``).

  ``L`` has the lower-triangular sparsity pattern of ``A``; ``relax`` (a
  scalar or an ``(n,)`` diagonal) is added to the diagonal first (adaptive
  relaxation guarantees existence).  Raises :class:`_ICholFailure` on a
  non-positive pivot.
  """
  A = sp.csc_matrix(A_csc)
  n = A.shape[0]
  L = sp.tril(A, format='csc').copy().astype(np.float64)
  if np.any(relax):
    shift = np.broadcast_to(np.asarray(relax, dtype=np.float64), (n,))
    L = sp.csc_matrix(L + sp.diags(shift, format='csc'))
  indptr, indices, data = L.indptr, L.indices, L.data
  pos_of = [dict() for _ in range(n)]
  for j in range(n):
    for p in range(indptr[j], indptr[j + 1]):
      pos_of[j][indices[p]] = p
  for k in range(n):
    dkk = data[pos_of[k][k]]
    if dkk <= 0.0:
      raise _ICholFailure()
    dkk = math.sqrt(dkk)
    data[pos_of[k][k]] = dkk
    for p in range(indptr[k], indptr[k + 1]):
      if indices[p] > k:
        data[p] /= dkk
    for p in range(indptr[k], indptr[k + 1]):
      i = indices[p]
      if i <= k:
        continue
      lik = data[p]
      crp = pos_of[i]                            # column j == i
      for p2 in range(indptr[k], indptr[k + 1]):
        m = indices[p2]
        if m < i:
          continue
        q = crp.get(m)
        if q is not None:
          data[q] -= lik * data[p2]
  return sp.csc_matrix((data, indices, indptr), shape=(n, n))


class Ic0Preconditioner:
  """RCM-reordered IC(0) factor of ``S~`` with two-triangular-solve apply.

  IC(0) of an SPD matrix can break down (non-positive pivot); real
  hard-sphere configurations do trigger it.  The factorization is then
  repeated on ``S~ + relaxed * Z`` with ``relaxed = 1, 2, 4, ...`` until it
  exists, where ``Z = diag(zeta)`` is the drag already on the diagonal
  (``zeta``: a scalar, or the ``(6,)`` rigid-body drag repeated per particle).
  The reference FSD code does the equivalent: it scales the drag term by
  ``ichol_relaxer = 1, 2, 4, ...``.

  ``relaxed`` reports the multiple of ``Z`` that was needed (0.0 ideally); a
  nonzero value degrades the factor toward block-Jacobi (safe direction) and
  is a prime suspect if the iteration count grows with N.
  """

  def __init__(self, stilde_csr, zeta, *, max_relax_doublings=20):
    n = stilde_csr.shape[0]
    self.perm = reverse_cuthill_mckee(sp.csc_matrix(stilde_csr), symmetric_mode=True)
    if np.ndim(zeta) == 0:
      unit = np.full(n, float(zeta))
    else:
      unit = np.tile(np.asarray(zeta, dtype=np.float64), n // len(zeta))[self.perm]
    P = stilde_csr.tocsr()[self.perm][:, self.perm]
    relax, L = 0.0, None
    trial = 0.0
    for _ in range(max_relax_doublings + 1):
      try:
        L = _ic0(P, relax=trial * unit)
        relax = trial
        break
      except _ICholFailure:
        trial = 1.0 if trial == 0.0 else trial * 2.0
    if L is None:
      raise RuntimeError('IC(0) failed to factor even after relaxation.')
    self.relaxed = relax
    self.L = sp.csr_matrix(L)
    self.LT = sp.csr_matrix(L.T)
    self.inv_perm = np.argsort(self.perm)

  def solve(self, b):
    """Apply ``S~^{-1} ~ P^T L^{-T} L^{-1} P`` to a ``(6N,)`` vector."""
    b = np.asarray(b, dtype=np.float64)
    bp = b[self.perm]
    w = spsolve_triangular(self.L, bp, lower=True)
    u = spsolve_triangular(self.LT, w, lower=False)
    out = np.empty_like(b)
    out[self.perm] = u
    return out


def build_ic0_from_state(state, a, eta, *, r_p, zeta, min_gap=None):
  """Convenience: build :class:`Ic0Preconditioner` for a ``SaddleState``."""
  box = np.asarray(state.rpy.real.box_matrix, dtype=np.float64)
  cart = np.asarray(state.positions, dtype=np.float64) @ box.T
  stilde = assemble_stilde(cart, box, a, eta, r_p, zeta, min_gap=min_gap)
  return Ic0Preconditioner(stilde, zeta)
