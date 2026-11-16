"""Near-field lubrication resistance operator ``R^nf`` (monodisperse spheres).

Phase 1 of Fast Stokesian Dynamics: the pairwise-additive, short-ranged
(``r_lub = 4a``), matrix-free linked-cell lubrication resistance.  The 22
tabulated scalar functions already have the two-body far-field multipole
subtracted (``R^nf = R^2B - R-bar^2B``), so this operator simply adds the
missing near-field moments that the PSE far-field mobility ``M`` cannot resolve.
It is fully additive: RPY / stresslet-RPY code paths never construct it.

Generalized coordinates.  Per particle the operator maps a generalized velocity
``(U, Omega, E)`` to a generalized force ``(F, L, S)`` with the packed layout

    g[..., 0:3]  = U / F       (translation / force, Cartesian)
    g[..., 3:6]  = Omega / L   (rotation / torque, Cartesian)
    g[..., 6:11] = E5 / S5     (rate of strain / stresslet, orthonormal 5-basis)

The rate-of-strain and stresslet use the *existing* orthonormal symmetric
traceless basis (:func:`jax_md.hydro.rpy_moments.stresslet_basis`) so that the
``R^nf_SU``/``R^nf_SE`` blocks add into the same stresslet vectors the
saddle-point RHS and stresslet output use in Phase 2 (Caveat B).

Tensor forms are taken verbatim from Fiore's FSD ``Lubrication.cu`` (the matched
pair with the table), with the unit vector ``r_hat`` pointing from the receiver
(center) particle ``i`` to the neighbor (sender) particle ``j`` -- identical to
the ``R = pos_j - pos_i`` convention there.  FSD assembles bare scalars in
``a = eta = 1`` units; here we restore physical dimensions with the Kim-Karrila
prefactors (:data:`_PREFACTOR_POWERS`).  The ``A`` (FU) prefactor ``6 pi eta a``
is verified analytically against the squeeze-flow lubrication limit; the
``G/H/M`` prefactors are confirmed near ``r = 4a`` by the far-field reduction
test (the analytic Jeffrey-Onishi gate is the deferred external pin).
"""

from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import ops

from jax_md import dataclasses
from jax_md import partition
from jax_md import space

from jax_md.hydro import rpy_moments
from jax_md.hydro.rpy_real_det_helpers import REAL_DTYPE, current_box_matrix
from jax_md.hydro.rpy_real_lattice_helpers import (
    _box_fn_supports_shear_kwargs,
    _is_traced_value,
    _neighbor_box_from_matrix,
    _worst_case_shear_neighbor_box,
)
from jax_md.hydro import sd_nearfield_table as nf_table


# Packed generalized-coordinate layout (per particle).
N_GEN = 11
SL_U = slice(0, 3)     # translation / force
SL_W = slice(3, 6)     # rotation / torque
SL_E = slice(6, 11)    # strain / stresslet (orthonormal 5-basis)


# Levi-Civita symbol.
_EPS_NP = np.zeros((3, 3, 3), dtype=np.float64)
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
  _EPS_NP[_i, _j, _k] = 1.0
  _EPS_NP[_i, _k, _j] = -1.0


def _kim_karrila_prefactors(a, eta):
  """Dimensional prefactors re-dimensionalizing the bare FSD resistance table.

  The regenerated table (``resistance_table.npz``) is in
  **Stokesian-Dynamics normalization** (``a = 1``, drag-scaled) and FSD applies
  it *bare* in every kernel -- no ``pi``, no ``(2a)^k``, no per-block numeric
  factor (Lubrication.cu RFU:280, RSU/G:583, RSE/M:1160).  The bare functions
  therefore already satisfy the near-contact rank-1 squeeze relation
  ``R_SE . R_FU = R_SU . R_FE``, which is what makes the force-free squeeze
  stresslet (hence eta'_inf) FINITE at contact.

  Re-dimensionalizing to physical ``(a, eta)`` must preserve that relation, so it
  uses the **uniform Brady-Bossis scaling** ``6 pi eta a^k`` on every block
  (``k`` = 1 + number of length factors), NOT the textbook Kim-Karrila per-block
  ``pi (a_i + a_j)^k`` numerics:

    A (FU)        : 6 pi eta a     (verified analytically; self-mobility)
    B (F-Omega)   : 6 pi eta a^2
    C (L-Omega)   : 6 pi eta a^3
    G (S-U / F-E) : 6 pi eta a^2
    H (S-Omega)   : 6 pi eta a^3
    M (S-E)       : 6 pi eta a^3

  Rank-1 check: ``p_A p_M / p_G^2 = (6)(6)/6^2 = 1`` -> the leading ``1/xi``
  cancels exactly (two-sphere squeeze probe: ``a*m/(g_su*g_fe) -> 1.0000``).

  PREVIOUS (BUGGY) prefactors -- textbook Kim-Karrila ``pi eta (a_i + a_j)^k``,
  kept here for retrieval.  These gave ``p_A p_M / p_G^2 = 6*8/4^2 = 3``, which
  broke the cancellation and left a spurious ``1/xi`` in eta'_inf (inflated and
  falsely cutoff-sensitive; only ``A`` happened to be correct):
      s = 2.0 * a  # a_i + a_j for equal spheres
      {'A': 3*pi*eta*s,   'B': pi*eta*s**2, 'C': pi*eta*s**3,
       'G': pi*eta*s**2,  'H': pi*eta*s**3, 'M': pi*eta*s**3}

  Returns a dict keyed by tensor family.
  """
  pi = np.pi
  return {
      'A': 6.0 * pi * eta * a,
      'B': 6.0 * pi * eta * a ** 2,
      'C': 6.0 * pi * eta * a ** 3,
      'G': 6.0 * pi * eta * a ** 2,
      'H': 6.0 * pi * eta * a ** 3,
      'M': 6.0 * pi * eta * a ** 3,
  }


def _outer(u, v):
  """Batched outer product ``u_i v_j`` -> (..., 3, 3)."""
  return u[..., :, None] * v[..., None, :]


def _dim_scalars(scalars, a, eta):
  """Dimensionalize the 22 bare table columns (FSD ``a = eta = 1`` units).

  Returns ``{name: (E,) array}`` for every column in
  :data:`sd_nearfield_table.COLUMN_NAMES`.  The prefactor family is the second
  letter of the column name (``'XA11' -> 'A'``, ..., ``'ZM12' -> 'M'``);
  self = "11", cross = "12".
  """
  pref = _kim_karrila_prefactors(a, eta)
  cidx = nf_table.COLUMN_INDEX
  return {name: pref[name[1]] * scalars[:, cidx[name]]
          for name in nf_table.COLUMN_NAMES}


def _a_block(X, Y, P, Iperp):
  """A-form 3x3 block ``X r r + Y (I - r r)`` (serves the A and C families)."""
  return X[:, None, None] * P + Y[:, None, None] * Iperp


def _g_tensor(XG, YG, rhat, P, Pt, eye):
  """Rank-3 G coupling: ``(E,3,3,3)`` stresslet ``S_ij`` from velocity ``U_k``.

  G_ijk = XG (r_i r_j - d_ij/3) r_k + YG (d_ik r_j + r_i d_jk - 2 r_i r_j r_k)
  """
  t1 = XG[:, None, None, None] * Pt[..., None] * rhat[:, None, None, :]
  dik_rj = eye[None, :, None, :] * rhat[:, None, :, None]  # d_ik r_j
  ri_djk = rhat[:, :, None, None] * eye[None, None, :, :]  # r_i d_jk
  rrr = P[..., None] * rhat[:, None, None, :]              # r_i r_j r_k
  t2 = YG[:, None, None, None] * (dik_rj + ri_djk - 2.0 * rrr)
  return t1 + t2


def _h_tensor(YH, rhat, epsr):
  """Rank-3 H coupling: ``(E,3,3,3)`` stresslet ``S_ij`` from rotation ``Omega_p``.

  H_ijp = YH (r_i eps_jpq r_q + r_j eps_ipq r_q); ``epsr_jp = eps_jpq r_q``
  (the ``eps . r`` acts on the last index).
  """
  ri_epsr = rhat[:, :, None, None] * epsr[:, None, :, :]   # r_i eps_jpq r_q
  rj_epsr = rhat[:, None, :, None] * epsr[:, :, None, :]   # r_j eps_ipq r_q
  return YH[:, None, None, None] * (ri_epsr + rj_epsr)


def _m_tensor(XM, YM, ZM, rhat, Pt, eye):
  """Rank-4 M coupling: ``(E,3,3,3,3)`` stresslet ``S_ij`` from strain ``E_kl``.

  See the near-field lubrication kernels of the original FSD code (and the
  comment block reproduced there).
  """
  d = eye
  # XM term: 3/2 (r_i r_j - d_ij/3)(r_k r_l - d_kl/3)
  tX = 1.5 * XM[:, None, None, None, None] * (Pt[:, :, :, None, None]
                                              * Pt[:, None, None, :, :])
  # YM term: 1/2 (r_i d_jl r_k + r_j d_il r_k + r_i d_jk r_l + r_j d_ik r_l
  #               - 4 r_i r_j r_k r_l)
  ri = rhat[:, :, None, None, None]
  rj = rhat[:, None, :, None, None]
  rk = rhat[:, None, None, :, None]
  rl = rhat[:, None, None, None, :]
  d_jl = d[None, None, :, None, :]
  d_il = d[None, :, None, None, :]
  d_jk = d[None, None, :, :, None]
  d_ik = d[None, :, None, :, None]
  d_ij = d[None, :, :, None, None]
  d_kl = d[None, None, None, :, :]
  tY = 0.5 * YM[:, None, None, None, None] * (
      ri * d_jl * rk + rj * d_il * rk + ri * d_jk * rl + rj * d_ik * rl
      - 4.0 * ri * rj * rk * rl)
  # ZM term: 1/2 ( d_ik d_jl + d_jk d_il - d_ij d_kl + r_i r_j d_kl
  #               + d_ij r_k r_l + r_i r_j r_k r_l
  #               - r_i d_jl r_k - r_j d_il r_k - r_i d_jk r_l - r_j d_ik r_l )
  tZ = 0.5 * ZM[:, None, None, None, None] * (
      d_ik * d_jl + d_jk * d_il - d_ij * d_kl
      + ri * rj * d_kl + d_ij * rk * rl + ri * rj * rk * rl
      - ri * d_jl * rk - rj * d_il * rk - ri * d_jk * rl - rj * d_ik * rl)
  return tX + tY + tZ


def _project_su(basis, T):
  """Rank-3 block onto the orthonormal 5-basis rows: ``(E,3,3,3) -> (E,5,3)``."""
  return jnp.einsum('aij,eijk->eak', basis, T)


def _project_se(basis, M):
  """Rank-4 block onto 5-basis rows and columns: ``(E,3,3,3,3) -> (E,5,5)``."""
  return jnp.einsum('aij,eijkl,bkl->eab', basis, M, basis)


def _assemble_gen_block(A, R_FW, R_LU, C, R_SU, R_SW, R_FE, R_LE, R_SE):
  """Pack the nine sub-blocks into the ``(E, 11, 11)`` generalized layout."""
  E = A.shape[0]
  R = jnp.zeros((E, N_GEN, N_GEN), dtype=A.dtype)
  R = R.at[:, SL_U, SL_U].set(A)
  R = R.at[:, SL_U, SL_W].set(R_FW)
  R = R.at[:, SL_W, SL_U].set(R_LU)
  R = R.at[:, SL_W, SL_W].set(C)
  R = R.at[:, SL_E, SL_U].set(R_SU)
  R = R.at[:, SL_E, SL_W].set(R_SW)
  R = R.at[:, SL_U, SL_E].set(R_FE)
  R = R.at[:, SL_W, SL_E].set(R_LE)
  R = R.at[:, SL_E, SL_E].set(R_SE)
  return R


def _build_pair_operators(rhat, scalars, a, eta):
  """Build per-edge generalized self/cross resistance blocks.

  Args:
    rhat: (E, 3) unit vectors from receiver i to sender j.
    scalars: (E, 22) interpolated near-field scalar functions (FSD bare units),
      column order :data:`sd_nearfield_table.COLUMN_NAMES`.
    a, eta: sphere radius and viscosity.

  Returns:
    (R_self, R_cross), each (E, 11, 11).  The edge contributes
    ``F_i += R_self @ g_i + R_cross @ g_j`` where ``g`` is the packed
    generalized velocity.
  """
  dtype = rhat.dtype
  eye = jnp.eye(3, dtype=dtype)
  eps = jnp.asarray(_EPS_NP, dtype=dtype)
  basis = jnp.asarray(rpy_moments.stresslet_basis(), dtype=dtype)  # (5,3,3)

  s = _dim_scalars(scalars, a, eta)

  # Geometric primitives (E, ...).
  P = _outer(rhat, rhat)                              # (E,3,3) r_i r_j
  Iperp = eye[None] - P                               # (E,3,3) delta - r r
  Pt = P - eye[None] / 3.0                            # (E,3,3) traceless r r
  # eps_klm r_m  -> (E,3,3); acts as (cross with r) on the right index.
  epsr = jnp.einsum('klm,em->ekl', eps, rhat)         # (E,3,3)

  # ---- 3x3 sub-blocks --------------------------------------------------
  # FU force from U: A.  (E,3,3)
  A11 = _a_block(s['XA11'], s['YA11'], P, Iperp)
  A12 = _a_block(s['XA12'], s['YA12'], P, Iperp)
  # LOmega torque from Omega: C.
  C11 = _a_block(s['XC11'], s['YC11'], P, Iperp)
  C12 = _a_block(s['XC12'], s['YC12'], P, Iperp)
  # F-Omega and L-U couplings (B family); see module docstring for signs.
  # FSD: fi += YB11*(-eps r . wi) + (-YB12)*(-eps r . wj); li += YB11*(eps r . ui)+YB12*(eps r . uj)
  # (eps r . w)_k = eps_klm r_m w_l = epsr_kl w_l.
  R_FW11 = -s['YB11'][:, None, None] * epsr   # F_i from Omega_i
  R_FW12 = s['YB12'][:, None, None] * epsr    # F_i from Omega_j (YB21 = -YB12)
  R_LU11 = s['YB11'][:, None, None] * epsr    # L_i from U_i
  R_LU12 = s['YB12'][:, None, None] * epsr    # L_i from U_j

  # ---- rank-3 G (S from U) and H (S from Omega) ------------------------
  G11 = _g_tensor(s['XG11'], s['YG11'], rhat, P, Pt, eye)
  G12 = _g_tensor(s['XG12'], s['YG12'], rhat, P, Pt, eye)
  H11 = _h_tensor(s['YH11'], rhat, epsr)
  H12 = _h_tensor(s['YH12'], rhat, epsr)

  # ---- rank-4 M (S from E) ---------------------------------------------
  M11 = _m_tensor(s['XM11'], s['YM11'], s['ZM11'], rhat, Pt, eye)
  M12 = _m_tensor(s['XM12'], s['YM12'], s['ZM12'], rhat, Pt, eye)

  # ---- map rank-3/4 blocks into the orthonormal 5-coordinate basis -----
  R_SU11 = _project_su(basis, G11)     # (E,5,3)
  R_SU12 = _project_su(basis, G12)
  R_SW11 = _project_su(basis, H11)     # S from Omega
  R_SW12 = _project_su(basis, H12)
  R_SE11 = _project_se(basis, M11)     # (E,5,5)
  R_SE12 = _project_se(basis, M12)

  # Symmetry: force-from-strain / torque-from-strain are transposes of
  # stresslet-from-velocity / stresslet-from-rotation.  The *self* blocks use
  # XG11/YH11 directly (positive transpose).  The *cross* blocks invoke the
  # Jeffrey-Onishi 21<-12 relations: XG21=-XG12, YG21=-YG12 (G is odd) so the
  # cross FE block is the NEGATIVE transpose; YH21=+YH12 (H is even) so the
  # cross LE block stays a positive transpose.
  R_FE11 = jnp.swapaxes(R_SU11, -1, -2)    # (E,3,5)
  R_FE12 = -jnp.swapaxes(R_SU12, -1, -2)
  R_LE11 = jnp.swapaxes(R_SW11, -1, -2)
  R_LE12 = jnp.swapaxes(R_SW12, -1, -2)

  R_self = _assemble_gen_block(A11, R_FW11, R_LU11, C11, R_SU11, R_SW11,
                               R_FE11, R_LE11, R_SE11)
  R_cross = _assemble_gen_block(A12, R_FW12, R_LU12, C12, R_SU12, R_SW12,
                                R_FE12, R_LE12, R_SE12)
  return R_self, R_cross


@dataclasses.dataclass
class NearFieldState:
  """State for the near-field resistance operator."""
  neighbors: partition.NeighborList
  box_matrix: jnp.ndarray
  fractional_coordinates: bool = dataclasses.static_field()


class PreparedNearField(NamedTuple):
  """Per-pair ``R^nf`` blocks precomputed at a FIXED configuration.

  During one saddle solve / Lanczos run the positions (and hence all pair
  geometry, table lookups, and 11x11 blocks) are constant, yet the matrix-free
  ``_core`` re-derives them on every matvec -- and the Chebyshev-Schur
  preconditioner alone does ``cheb_degree`` matvecs per GMRES iteration.  The
  reference CUDA FSD amortizes this setup once per step.  ``prepare`` runs the
  geometry + table + block assembly once; :func:`apply_prepared_blocks` then
  reduces each matvec to gather -> batched block multiply -> ``segment_sum``.

  Fields (a plain ``NamedTuple`` pytree -- deliberately NOT stored on
  ``NearFieldState``, so state treedefs and jit caches are unaffected):
    self_blocks: ``(N, 11, 11)`` -- the masked ``R_self`` edge blocks already
      segment-summed per receiver (the self half of the matvec collapses to a
      single dense per-particle block multiply).
    cross_blocks: ``(E, 11, 11)`` -- masked per-directed-edge ``R_cross``
      blocks (edge mask pre-applied; masked edges are exactly zero).  Memory:
      ``E*121`` floats, ~150 MB at N=4000 / max_k~80 in float32.
    receivers, senders: ``(E,)`` int32 directed-edge endpoints.
    has_neighbor: ``(N,)`` bool -- >=1 live lubrication edge (same mask as
      ``diagonal_FU_mask_prepared``).
    pair_rhat, pair_fu_scalars: ``(E//2,3)`` directions and ``(E//2,10)``
      dimensional FU scalars for analytic Brownian sampling. Live unordered
      pairs are packed into a fixed-capacity buffer; padding is exactly zero.
    pair_receivers, pair_senders: ``(E//2,)`` unordered-pair endpoints.
    ic0_factor, cg_data: optional saddle-preconditioner data attached by
      ``sd_preconditioners.prepare_data`` (``None`` otherwise), so one
      prepared object can be shared by every solve at a configuration. They
      are valid only at this position/box configuration and are never read by
      the physical near-field kernels.

  TODO(perf): a Dense edge list has ``receivers == repeat(arange(N), max_k)``,
  which makes the ``segment_sum`` in :func:`apply_prepared_blocks` (and its
  ``_FU`` twin) a contiguous row reduction over ``(N, max_k)`` -- see
  ``rpy_real_det._sum_by_receiver``.  Exploiting it here needs ``max_k`` on this
  struct, and a plain int field would not survive: the pytree is passed traced
  (``sd_saddle.py``, ``prepared_nf`` is a traced trailing arg), so the field
  would arrive as a tracer while ``reshape`` needs static dims.  Storing
  ``receivers`` itself as ``(N, max_k)`` for Dense would carry the shape
  statically instead, at the cost of the ``(E,)`` contract above.
  """
  self_blocks: jnp.ndarray
  cross_blocks: jnp.ndarray
  receivers: jnp.ndarray
  senders: jnp.ndarray
  has_neighbor: jnp.ndarray
  pair_rhat: jnp.ndarray
  pair_fu_scalars: jnp.ndarray
  pair_receivers: jnp.ndarray
  pair_senders: jnp.ndarray
  ic0_factor: object = None
  cg_data: object = None


def apply_prepared_blocks(prepared: PreparedNearField, gen_velocity):
  """``R^nf @ gen_velocity`` from precomputed blocks; ``(N, 11) -> (N, 11)``.

  Numerically equivalent to ``apply_prepared`` at the configuration
  ``prepared`` was built for (pinned by ``test_prepared_blocks_match_core``).
  """
  gv = jnp.asarray(gen_velocity, dtype=REAL_DTYPE)
  n = prepared.self_blocks.shape[0]
  out = jnp.einsum('nab,nb->na', prepared.self_blocks, gv)
  cross = jnp.einsum('eab,eb->ea', prepared.cross_blocks,
                     gv[prepared.senders])
  # TODO(perf): Dense row reduction blocked on ``max_k`` -- see the TODO in the
  # ``PreparedNearField`` docstring.
  return out + ops.segment_sum(cross, prepared.receivers, n)


def apply_prepared_blocks_FU(prepared: PreparedNearField, u6):
  """``R^nf_FU @ u6`` from precomputed blocks; ``(N, 6) -> (N, 6)``.

  Exact FU sub-block of :func:`apply_prepared_blocks` (the discarded strain
  columns would multiply zeros), at ~(6/11)^2 of the flops -- this is the
  Chebyshev-Schur ``S~`` inner matvec.
  """
  u6 = jnp.asarray(u6, dtype=REAL_DTYPE)
  n = prepared.self_blocks.shape[0]
  out = jnp.einsum('nab,nb->na', prepared.self_blocks[:, :6, :6], u6)
  cross = jnp.einsum('eab,eb->ea', prepared.cross_blocks[:, :6, :6],
                     u6[prepared.senders])
  # TODO(perf): as in :func:`apply_prepared_blocks`, and this is the hottest
  # near-field site -- the Chebyshev-Schur inner matvec runs once per GMRES
  # iteration, so it is where a Dense row reduction would pay most.
  return out + ops.segment_sum(cross, prepared.receivers, n)


def prepared_diag_FU(prepared: PreparedNearField):
  """``(N, 6)`` diagonal of ``R^nf_FU`` read off the summed self blocks."""
  return jnp.diagonal(prepared.self_blocks[:, :6, :6], axis1=-2, axis2=-1)


def _gamma(k, unit_roundoff):
  """Rounding-error constant ``gamma_k = k u / (1 - k u)`` (Higham 2002, Ch. 3)."""
  ku = k * unit_roundoff
  return ku / (1.0 - ku)


def prepared_scaled_schur_FU(prepared: PreparedNearField, zeta):
  """Jacobi-scaled blocks of ``S~ = Z + R^nf_FU`` from prepared data.

  ``Z = diag(zeta)`` per particle, with ``zeta`` a scalar or the ``(6,)``
  rigid-body drag ``[translation x3, rotation x3]``.

  Returns ``(self_scaled (N,6,6), cross_scaled (E,6,6))`` for
  ``H = D^-1/2 S~ D^-1/2`` with ``D = diag(S~)``: the summed self block plus
  drag, and one block per directed edge (row block = receiver).  These are
  exactly the blocks :func:`apply_prepared_blocks_FU` applies.
  """
  self6 = prepared.self_blocks[:, :6, :6]
  eye = jnp.eye(6, dtype=self6.dtype)
  self6 = self6 + jnp.asarray(zeta, dtype=self6.dtype) * eye     # diag(zeta)
  scale = 1.0 / jnp.sqrt(jnp.diagonal(self6, axis1=-2, axis2=-1))   # (N,6)
  self_scaled = self6 * scale[:, :, None] * scale[:, None, :]
  cross_scaled = (prepared.cross_blocks[:, :6, :6]
                  * scale[prepared.receivers][:, :, None]
                  * scale[prepared.senders][:, None, :])
  return self_scaled, cross_scaled


def prepared_gershgorin_FU(prepared: PreparedNearField, zeta):
  """Certified upper bound on ``lambda_max(D^-1/2 (Z + R^nf_FU) D^-1/2)``.

  Row-sum Gershgorin bound (Saad 2003, Thm 4.6) of the Jacobi-scaled operator
  the Chebyshev-Schur preconditioner applies.  Absolute values are taken
  AFTER the per-receiver self blocks are summed (their pair cancellations are
  real matrix entries), and per directed edge for the cross blocks; a pair
  present as several edges (periodic images) is therefore over-, never
  under-counted.

  Rounding: every row sum adds ``n_i = 6 (1 + deg_i)`` nonnegative terms, each
  formed by two products and a ``1/sqrt`` per scale factor.  The computed sum
  is inflated by ``1 + 2 gamma_{n_i + 16}`` (product and summation error
  bounds, Higham 2002, Ch. 3 and 4; the extra 16 covers up to a few ulps of
  GPU ``sqrt``/division),
  which bounds the exact row sum of the stored-precision blocks.  ``deg_i``
  counts every edge slot routed to receiver ``i`` (masked slots included),
  which only enlarges the margin.
  """
  self_scaled, cross_scaled = prepared_scaled_schur_FU(prepared, zeta)
  n = self_scaled.shape[0]
  rows = jnp.sum(jnp.abs(self_scaled), axis=-1)                      # (N,6)
  rows = rows + ops.segment_sum(
      jnp.sum(jnp.abs(cross_scaled), axis=-1), prepared.receivers, n)
  deg = ops.segment_sum(
      jnp.ones(prepared.receivers.shape, dtype=rows.dtype),
      prepared.receivers, n)
  u = jnp.finfo(rows.dtype).eps / 2
  margin = 1.0 + 2.0 * _gamma(6.0 * (1.0 + deg) + 16.0, u)            # (N,)
  return jnp.max(rows * margin[:, None])


def prepared_block_gershgorin_FU(prepared: PreparedNearField, zeta):
  """Block-Gershgorin upper bound on the same ``lambda_max`` (OPTIONAL).

  Feingold & Varga (1962), Thm 2, for symmetric ``H`` with ``6 x 6`` particle
  blocks: ``lambda_max(H) <= max_p [lambda_max(H_pp) + sum_q ||H_pq||_2]``.
  Nearly exact for isolated close pairs (rank-one squeeze cross block), but
  can be looser than :func:`prepared_gershgorin_FU` in dense clusters, so it is
  only ever combined with it through a minimum.

  Unlike the scalar bound, the rounding margin here is NOT formal: dense
  ``eigh``/SVD are backward stable with an unspecified modest ``p(n)``; we
  add ``64 * 6 * u`` times the Frobenius norms involved.
  """
  self_scaled, cross_scaled = prepared_scaled_schur_FU(prepared, zeta)
  n = self_scaled.shape[0]
  lam_self = jnp.linalg.eigvalsh(self_scaled)[:, -1]
  norm_cross = jnp.linalg.svd(cross_scaled, compute_uv=False)[:, 0]
  fro_self = jnp.sqrt(jnp.sum(self_scaled ** 2, axis=(-2, -1)))
  fro_cross = jnp.sqrt(jnp.sum(cross_scaled ** 2, axis=(-2, -1)))
  u = jnp.finfo(self_scaled.dtype).eps / 2
  slack = 64.0 * 6.0 * u * (
      fro_self + ops.segment_sum(fro_cross, prepared.receivers, n))
  radius = ops.segment_sum(norm_cross, prepared.receivers, n)
  return jnp.max(lam_self + radius + slack)


def prepared_cheb_upper_FU(prepared: PreparedNearField, zeta, *, block=False):
  """Certified Chebyshev interval upper end: scalar, or min(scalar, block)."""
  hi = prepared_gershgorin_FU(prepared, zeta)
  if block:
    hi = jnp.minimum(hi, prepared_block_gershgorin_FU(prepared, zeta))
  return hi


def close_pair_blocks_FU(prepared: PreparedNearField, positions, box, *,
                         r_p, fractional=True):
  """FU lubrication blocks of the unordered pairs closer than ``r_p``.

  Rebuilds the ``6 x 6`` force/torque-velocity blocks from the packed pair
  directions and the ten dimensional scalars ``pair_fu_scalars`` (table
  order ``XA11, XA12, YA11, YA12, YB11, YB12, XC11, XC12, YC11, YC12``), and
  zeroes every pair whose minimum-image distance is ``r_p`` or more. The pair
  buffer keeps its capacity: distant and padding slots are zero, not dropped,
  so the result has a static shape. Saddle preconditioners use this truncated
  operator; the physical resistance never does.

  Returns ``(diagonal (N,6,6), cross (P,6,6), receivers (P,), senders (P,))``.
  ``diagonal`` is the sum of the self blocks per particle. ``cross[p]`` couples
  the velocity of ``senders[p]`` to the force on ``receivers[p]``, and its
  transpose the reverse; :func:`apply_close_pair_blocks_FU` applies both.
  """
  n = positions.shape[0]
  i, j = prepared.pair_receivers, prepared.pair_senders
  cart = positions @ box.T if fractional else positions
  delta = (cart[j] - cart[i]) @ jnp.linalg.inv(box).T
  delta = (delta - jnp.round(delta)) @ box.T
  keep = (i != j) & (jnp.sum(delta * delta, axis=-1) < r_p * r_p)
  s = jnp.where(keep[:, None], prepared.pair_fu_scalars, 0.)
  xa11, xa12, ya11, ya12, yb11, yb12, xc11, xc12, yc11, yc12 = (
      s[:, k, None, None] for k in range(10))

  rhat = prepared.pair_rhat
  x, y, z = rhat.T
  zero = jnp.zeros_like(x)
  eps = jnp.stack([zero, z, -y, -z, zero, x, y, -x, zero], -1)
  eps = eps.reshape((-1, 3, 3))
  parallel = rhat[:, :, None] * rhat[:, None, :]
  transverse = jnp.eye(3, dtype=rhat.dtype) - parallel

  def assemble(uu, uw, wu, ww):
    return jnp.concatenate([jnp.concatenate([uu, uw], -1),
                            jnp.concatenate([wu, ww], -1)], -2)

  translation = xa11 * parallel + ya11 * transverse
  rotation = xc11 * parallel + yc11 * transverse
  coupling = yb11 * eps
  self_receiver = assemble(translation, -coupling, coupling, rotation)
  self_sender = assemble(translation, coupling, -coupling, rotation)
  cross_coupling = yb12 * eps
  cross = assemble(xa12 * parallel + ya12 * transverse, cross_coupling,
                   cross_coupling, xc12 * parallel + yc12 * transverse)
  diagonal = (ops.segment_sum(self_receiver, i, n)
              + ops.segment_sum(self_sender, j, n))
  return diagonal, cross, i, j


def apply_close_pair_blocks_FU(blocks, velocity):
  """Apply the truncated resistance of :func:`close_pair_blocks_FU`."""
  diagonal, cross, i, j = blocks
  n = velocity.shape[0]
  return (jnp.einsum('nab,nb->na', diagonal, velocity)
          + ops.segment_sum(
              jnp.einsum('eab,eb->ea', cross, velocity[j]), i, n)
          + ops.segment_sum(
              jnp.einsum('eba,eb->ea', cross, velocity[i]), j, n))


def build_nearfield_resistance(
    space_fns,
    a,
    eta,
    *,
    r_lub: Optional[float] = None,
    min_gap: Optional[float] = None,
    fractional_coordinates: bool = True,
    dr_threshold: Optional[float] = None,
    capacity_multiplier: float = 1.25,
    extra_capacity: int = 0,
    disable_cell_list: bool = False,
    neighbor_format: partition.NeighborListFormat = (
        partition.NeighborListFormat.Dense),
):
  """Construct the matrix-free near-field lubrication resistance operator.

  Args:
    space_fns: ``(displacement_fn, shift_fn)`` or ``+(box_fn)`` for shearing.
    a, eta: sphere radius and viscosity.
    r_lub: lubrication cutoff (default ``4a``).
    min_gap: lubrication clamp, a surface gap in units of ``a`` (default
      ``1e-3``). Pairs closer than it, overlapping pairs included, take the
      resistance at exactly that gap. ``0`` uses the whole table in
      float64; float32 never goes below ``1e-5``. See
      :func:`sd_nearfield_table.resolve_min_gap`.
    fractional_coordinates: positions in ``[0,1)^d`` (default) or real.
    dr_threshold, capacity_multiplier, disable_cell_list: neighbor-list knobs.
      NOTE ``capacity_multiplier`` means something different for the two
      ``neighbor_format`` choices: for ``Dense`` it scales a per-particle buffer
      width (and the ``N * max_k`` buffer then carries several times the live
      edge count as *accidental* slack), whereas for ``Sparse`` it is headroom
      on the *total* pair count, so 1.25 really is 25%.  Under ``Sparse``, on
      configurations whose coordination grows over the run (aggregation,
      quenches), size this from the expected final pair count and check
      ``state.neighbors.did_buffer_overflow``.
    extra_capacity: additional neighbor slots beyond the allocation estimate.
      This is *per particle* for both Dense and Sparse neighbor lists, and it
      directly increases the edge count ``E`` that every near-field matvec
      streams -- keep it small.  A value supplied to ``init_fn`` overrides this
      construction-time default.
    neighbor_format: ``Dense`` (default) or ``Sparse``.  Both enumerate the same
      directed edges and agree bit-for-bit -- the ``segment_sum`` is over the
      same receiver partition, in the same order -- so this is purely a
      cost/allocation trade-off.

      ``Sparse`` is the faster option on heterogeneous configurations.  The edge
      count ``E`` drives the whole near-field cost: the Chebyshev-Schur
      preconditioner does ``cheb_degree`` applies of ``R^nf_FU`` per GMRES
      iteration (~1e4 per SD step), each one a gather -> block multiply ->
      ``segment_sum`` over all ``E`` edges.  ``Dense`` allocates
      ``E = N * max_k`` with ``max_k`` sized by the single most-crowded
      particle, so a clustered config pays worst-case occupancy on *every*
      particle -- measured 2-3x more edges streamed than are live, a penalty no
      capacity multiplier can remove.  ``Sparse`` allocates from the true pair
      count instead, so ``E`` tracks the live edges; the flip side is that it
      gives up Dense's accidental overflow slack (see ``capacity_multiplier``).

      NOTE ``OrderedSparse`` is NOT valid here: the near-field matvec
      ``segment_sum``s over receivers and needs both ``i->j`` and ``j->i``.

  Returns:
    ``(init_fn, apply_fn)``.

    ``init_fn(positions, **shear_kwargs) -> NearFieldState`` allocates the
    ``r_lub`` neighbor list (at the worst-case shear box when ``box_fn`` is
    given, to avoid ``cell_size_too_small``).

    ``apply_fn(state, positions, gen_velocity, **shear_kwargs) ->
    (gen_force, next_state)`` where both generalized vectors are ``(N, 11)``
    with the packed ``[U, Omega, E5]`` / ``[F, L, S5]`` layout.  Uses a
    minimum-image kernel; valid when ``r_lub <= 0.5 * min box dimension``.
  """
  if r_lub is None:
    r_lub = nf_table.R_LUB_OVER_A * float(a)
  if r_lub <= 0.0:
    raise ValueError('r_lub must be positive.')
  if dr_threshold is None:
    dr_threshold = 0.1 * r_lub

  if neighbor_format is partition.NeighborListFormat.OrderedSparse:
    raise ValueError(
        'neighbor_format=OrderedSparse is invalid for the near-field '
        'resistance: the matvec segment-sums over receivers and needs both '
        'i->j and j->i edges.  Use Sparse or Dense.')
  _sparse_nbrs = partition.is_sparse(neighbor_format)

  if len(space_fns) < 2:
    raise ValueError('space_fns must contain displacement and shift functions.')
  displacement_fn, _ = space_fns[:2]
  box_fn = space_fns[2] if len(space_fns) > 2 else None

  r_lub2 = float(r_lub * r_lub)
  table = nf_table.load_resistance_table()

  neighbor_fn = partition.neighbor_list(
      displacement_fn,
      box=1.0,
      r_cutoff=r_lub,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      mask_self=False,
      fractional_coordinates=fractional_coordinates,
      format=neighbor_format,
  )

  def _allocate(positions, box_matrix, **kwargs):
    neighbor_kwargs = dict(kwargs)
    allocation_extra_capacity = int(
        neighbor_kwargs.pop('extra_capacity', extra_capacity))
    neighbor_box = _neighbor_box_from_matrix(box_matrix, fractional_coordinates)
    dim = int(positions.shape[1])
    if box_fn is not None and fractional_coordinates and neighbor_box is not None:
      if (not _is_traced_value(neighbor_box)
          and _box_fn_supports_shear_kwargs(box_fn, dim)):
        worst_np = _worst_case_shear_neighbor_box(
            box_fn, dim, np.asarray(neighbor_box, dtype=np.float64))
        neighbor_box = jnp.asarray(worst_np, dtype=neighbor_box.dtype)
      neighbor_kwargs['box'] = neighbor_box
    elif neighbor_box is not None:
      neighbor_kwargs.setdefault('box', neighbor_box)
    else:
      neighbor_kwargs.pop('box', None)
    return neighbor_fn.allocate(positions,
                                extra_capacity=allocation_extra_capacity,
                                **neighbor_kwargs)

  def init_fn(positions, **kwargs):
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    init_kwargs = dict(kwargs)
    allocation_extra_capacity = init_kwargs.pop(
        'extra_capacity', extra_capacity)
    dim = int(positions.shape[1])
    box_matrix = current_box_matrix(
        displacement_fn, box_fn, dim,
        fractional_coordinates=fractional_coordinates, **init_kwargs)
    neighbors = _allocate(
        positions, box_matrix, extra_capacity=allocation_extra_capacity,
        **init_kwargs)
    return NearFieldState(
        neighbors=neighbors,
        box_matrix=box_matrix,
        fractional_coordinates=fractional_coordinates,
    )

  def _edge_geometry(positions, neighbor_idx, neighbor_mask, box_matrix):
    """Shared edge list + geometry + interpolated scalars (receiver i, sender j).

    Returns ``(receivers, senders, rhat, scalars, edge_mask, N)`` with all
    masked-off edges zeroed.  Used by both the full resistance apply and the
    on-device FU-diagonal extraction so they stay in lock-step.
    """
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    box_matrix = jnp.asarray(box_matrix, dtype=REAL_DTYPE)
    N = positions.shape[0]

    if fractional_coordinates:
      positions_frac = positions
    else:
      positions_frac = space.transform(jnp.linalg.inv(box_matrix), positions)

    # Both formats -> flat directed edge list (receiver i, sender j).
    neighbor_idx = jnp.asarray(neighbor_idx, dtype=jnp.int32)
    if _sparse_nbrs:
      # jax_md packs Sparse as ``stack((receiver_idx, sender_idx))`` where
      # ``sender_idx`` is the broadcast ``arange(N)`` (the centre particle) and
      # ``receiver_idx`` is its neighbour -- the opposite of the naming used
      # here, so idx[1] is our receiver i and idx[0] our sender j.  This makes
      # the Sparse edge list agree with the Dense one, whose receiver is the row
      # (centre) index.  Overflow slots have BOTH entries set to N, so the
      # ``idx[0] < N`` test in ``partition.neighbor_list_mask`` covers both;
      # clamp them so the gathers stay in range and let ``edge_mask`` zero the
      # contribution.
      flat_mask = neighbor_mask
      receivers = jnp.where(flat_mask, neighbor_idx[1], 0)
      senders = jnp.where(flat_mask, neighbor_idx[0], 0)
    else:
      if neighbor_idx.ndim == 1:
        neighbor_idx = neighbor_idx[:, None]
        neighbor_mask = neighbor_mask[:, None]
      max_k = neighbor_idx.shape[1]
      receivers = jnp.repeat(jnp.arange(N, dtype=jnp.int32), max_k)
      senders = jnp.where(neighbor_mask, neighbor_idx, 0).ravel()
      flat_mask = neighbor_mask.ravel()

    # Minimum-image displacement (handles shear via the live deformed box).
    # ``delta - round(delta)`` is exactly odd in ``delta``, so the two directed
    # edges of a pair see the same distance, the same table scalars and
    # exactly opposite directions: their cross blocks are exact transposes and
    # ``R^nf`` is the pairwise sum of one pair tensor per pair (Fiore & Swan
    # 2019, Sec. 2). ``mod(delta + 0.5, 1) - 0.5`` rounds the two edges
    # differently; near contact the ``1/gap`` scalars amplify that to a
    # per-cent asymmetry in float32.
    delta_frac = positions_frac[senders] - positions_frac[receivers]
    delta_frac = delta_frac - jnp.round(delta_frac)
    rij = space.transform(box_matrix, delta_frac)
    r2 = jnp.sum(rij * rij, axis=-1)

    is_self = receivers == senders
    edge_mask = flat_mask & (~is_self) & (r2 < r_lub2) & (r2 > 0.0)

    safe_r = jnp.where(edge_mask, jnp.sqrt(jnp.maximum(r2, 1e-30)), 1.0)
    rhat = jnp.where(edge_mask[:, None], rij / safe_r[:, None], 0.0)

    scalars = nf_table.interpolate_scalars(safe_r, a, table, min_gap=min_gap)
    scalars = jnp.where(edge_mask[:, None], scalars, 0.0)
    return receivers, senders, rhat, scalars, edge_mask, N

  @jax.jit
  def _core(positions, gen_velocity, neighbor_idx, neighbor_mask, box_matrix):
    gen_velocity = jnp.asarray(gen_velocity, dtype=REAL_DTYPE)
    receivers, senders, rhat, scalars, edge_mask, N = _edge_geometry(
        positions, neighbor_idx, neighbor_mask, box_matrix)

    R_self, R_cross = _build_pair_operators(rhat, scalars, a, eta)
    g_recv = gen_velocity[receivers]
    g_send = gen_velocity[senders]
    contrib = (jnp.einsum('eab,eb->ea', R_self, g_recv)
               + jnp.einsum('eab,eb->ea', R_cross, g_send))
    contrib = jnp.where(edge_mask[:, None], contrib, 0.0)
    # TODO(perf): in the Dense branch of ``_edge_geometry`` the receivers are
    # ``repeat(arange(N), max_k)``, so this is a contiguous row reduction over
    # ``(N, max_k)`` -- see ``rpy_real_det._sum_by_receiver``.  Both dims are
    # static here and no path pads or reorders the edges, so the rewrite is
    # mechanical; the Sparse branch must keep ``segment_sum``.
    return ops.segment_sum(contrib, receivers, N)

  _pref_diag = _kim_karrila_prefactors(a, eta)
  _cidx_diag = nf_table.COLUMN_INDEX

  @jax.jit
  def _core_diag_FU(positions, neighbor_idx, neighbor_mask, box_matrix):
    """On-device diagonal of the ``R^nf_FU`` (6N) block, packed ``(N, 6)``.

    ``diag(sum_e R_self_e) = sum_e diag(R_self_e)``, so this is the segment-sum
    of the per-edge FU self-block diagonal -- the on-device equivalent of the
    host :func:`sd_saddle.nearfield_FU_diagonal`.  Feeds the diagonal-Schur
    preconditioner ``S~ = zeta I + diag(R^nf_FU)``.

    Only the translational ``A`` and rotational ``C`` self-blocks have nonzero
    FU diagonal (``A11 = XA*P + YA*Iperp`` etc.), so we evaluate just those four
    scalar families rather than the full 11x11 pair operators -- the diagonal
    entry along axis ``k`` is ``X*rhat_k^2 + Y*(1 - rhat_k^2)``.
    """
    receivers, _senders, rhat, scalars, edge_mask, N = _edge_geometry(
        positions, neighbor_idx, neighbor_mask, box_matrix)
    rh2 = rhat * rhat                                          # (E,3)
    XA = _pref_diag['A'] * scalars[:, _cidx_diag['XA11']]
    YA = _pref_diag['A'] * scalars[:, _cidx_diag['YA11']]
    XC = _pref_diag['C'] * scalars[:, _cidx_diag['XC11']]
    YC = _pref_diag['C'] * scalars[:, _cidx_diag['YC11']]
    diag_A = XA[:, None] * rh2 + YA[:, None] * (1.0 - rh2)     # (E,3) translation
    diag_C = XC[:, None] * rh2 + YC[:, None] * (1.0 - rh2)     # (E,3) rotation
    diag_edge = jnp.concatenate([diag_A, diag_C], axis=-1)     # (E,6)
    diag_edge = jnp.where(edge_mask[:, None], diag_edge, 0.0)
    # TODO(perf): Dense row reduction applies to both sums below, exactly as in
    # ``_core`` -- see ``rpy_real_det._sum_by_receiver``.
    diag6 = ops.segment_sum(diag_edge, receivers, N)          # (N,6)
    # A particle is "neighbored" iff it has >=1 live lubrication edge -- the
    # exact mask the near-field Brownian Shift/Proj separation needs (matches
    # the host ``nearfield_FU_diagonal`` ``has_neighbor``).
    has_neighbor = ops.segment_sum(
        edge_mask.astype(jnp.int32), receivers, N) > 0       # (N,)
    return diag6, has_neighbor

  @jax.jit
  def _prepare_core(positions, neighbor_idx, neighbor_mask, box_matrix):
    """One-time geometry + table + block assembly for a fixed configuration."""
    receivers, senders, rhat, scalars, edge_mask, N = _edge_geometry(
        positions, neighbor_idx, neighbor_mask, box_matrix)
    R_self, R_cross = _build_pair_operators(rhat, scalars, a, eta)
    m = edge_mask[:, None, None]
    R_self = jnp.where(m, R_self, 0.0)
    R_cross = jnp.where(m, R_cross, 0.0)
    # TODO(perf): Dense row reduction applies to both sums below (prepare-time,
    # so once per configuration) -- see ``rpy_real_det._sum_by_receiver``.
    self_blocks = ops.segment_sum(R_self, receivers, N)
    has_neighbor = ops.segment_sum(
        edge_mask.astype(jnp.int32), receivers, N) > 0
    unique_pair = edge_mask & (receivers < senders)
    dimensional = _dim_scalars(scalars, a, eta)
    fu_scalars = jnp.stack(
        [dimensional[name] for name in nf_table.COLUMN_NAMES[:10]], axis=-1)
    # Every live unordered pair has two directed edges, so E//2 is a safe
    # fixed capacity for either supported neighbor format. Packing halves
    # the random-vector storage and avoids generating noise for reverse edges.
    # Overflowed neighbor lists are invalid for the deterministic operator too.
    pair_index = jnp.nonzero(
        unique_pair, size=receivers.shape[0] // 2,
        fill_value=receivers.shape[0])[0]

    def pack(values):
      return values.at[pair_index].get(mode='fill', fill_value=0)

    return PreparedNearField(
        self_blocks=self_blocks,
        cross_blocks=R_cross,
        receivers=receivers,
        senders=senders,
        has_neighbor=has_neighbor,
        pair_rhat=pack(rhat),
        pair_fu_scalars=pack(fu_scalars),
        pair_receivers=pack(receivers),
        pair_senders=pack(senders),
    )

  def prepare_fn(state, positions):
    """Precompute :class:`PreparedNearField` reusing ``state.neighbors`` as-is.

    Same fixed-configuration contract as ``apply_prepared``: the caller
    guarantees ``state.neighbors`` / ``state.box_matrix`` were built for
    ``positions``.  Amortize over repeated matvecs via
    :func:`apply_prepared_blocks` / :func:`apply_prepared_blocks_FU`.
    """
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    return _prepare_core(positions, state.neighbors.idx,
                         partition.neighbor_list_mask(state.neighbors),
                         state.box_matrix)

  def _update_neighbors(state, positions, box_matrix, **kwargs):
    # Always pass the resolved box explicitly in fractional coordinates: the
    # stored neighbor list was allocated with a matrix ``box`` (worst-case
    # shear under a live ``box_fn``), so an update without one would fall back
    # to the builder's scalar default and the two ``lax.cond`` branches inside
    # ``partition.neighbor_list`` would carry mismatched box pytree leaves
    # (scalar vs (3,3)).  Mirrors the real-space update in ``rpy_real_det``.
    neighbor_kwargs = dict(kwargs)
    neighbor_box = _neighbor_box_from_matrix(box_matrix, fractional_coordinates)
    if neighbor_box is not None:
      neighbor_kwargs.setdefault('box', neighbor_box)
    else:
      neighbor_kwargs.pop('box', None)
    return state.neighbors.update(positions, **neighbor_kwargs)

  def apply_fn(state, positions, gen_velocity, **kwargs):
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    dim = int(positions.shape[1])
    box_matrix = current_box_matrix(
        displacement_fn, box_fn, dim,
        fractional_coordinates=fractional_coordinates, **kwargs)
    neighbors = _update_neighbors(state, positions, box_matrix, **kwargs)
    gen_force = _core(positions, gen_velocity, neighbors.idx,
                      partition.neighbor_list_mask(neighbors), box_matrix)
    next_state = NearFieldState(
        neighbors=neighbors,
        box_matrix=box_matrix,
        fractional_coordinates=fractional_coordinates,
    )
    return gen_force, next_state

  def diagonal_FU_fn(state, positions, **kwargs):
    """``(N, 6)`` diagonal of the near-field ``R^nf_FU`` block (on-device)."""
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    dim = int(positions.shape[1])
    box_matrix = current_box_matrix(
        displacement_fn, box_fn, dim,
        fractional_coordinates=fractional_coordinates, **kwargs)
    neighbors = _update_neighbors(state, positions, box_matrix, **kwargs)
    diag6, _ = _core_diag_FU(positions, neighbors.idx,
                             partition.neighbor_list_mask(neighbors), box_matrix)
    return diag6

  def apply_prepared_fn(state, positions, gen_velocity):
    """Apply ``R^nf`` reusing ``state.neighbors`` as-is (no ``.update()``).

    For repeated matvecs at a FIXED configuration (e.g. one GMRES solve): the
    caller guarantees ``state.neighbors`` and ``state.box_matrix`` were built
    for ``positions``, so the per-matvec neighbor rebuild -- otherwise paid on
    every iteration -- is skipped.  Returns just the ``(N, 11)`` gen-force.
    """
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    return _core(positions, gen_velocity, state.neighbors.idx,
                 partition.neighbor_list_mask(state.neighbors),
                 state.box_matrix)

  def diagonal_FU_prepared_fn(state, positions):
    """``diagonal_FU`` reusing ``state.neighbors`` as-is (no ``.update()``)."""
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    diag6, _ = _core_diag_FU(positions, state.neighbors.idx,
                             partition.neighbor_list_mask(state.neighbors),
                             state.box_matrix)
    return diag6

  def diagonal_FU_mask_prepared_fn(state, positions):
    """``(diag6 (N,6), has_neighbor (N,))`` reusing ``state.neighbors`` as-is.

    The near-field Brownian square root needs both the diagonal (for the Jacobi
    split ``D``) and the exact neighbored mask (for the Shift/Proj separation).
    """
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    return _core_diag_FU(positions, state.neighbors.idx,
                         partition.neighbor_list_mask(state.neighbors),
                         state.box_matrix)

  apply_fn.diagonal_FU = diagonal_FU_fn
  apply_fn.apply_prepared = apply_prepared_fn
  apply_fn.diagonal_FU_prepared = diagonal_FU_prepared_fn
  apply_fn.diagonal_FU_mask_prepared = diagonal_FU_mask_prepared_fn
  apply_fn.prepare = prepare_fn
  apply_fn.apply_blocks = apply_prepared_blocks
  apply_fn.apply_blocks_FU = apply_prepared_blocks_FU
  apply_fn.prepared_diag_FU = prepared_diag_FU
  apply_fn.prepared_cheb_upper_FU = prepared_cheb_upper_FU
  apply_fn.min_gap = nf_table.resolve_min_gap(min_gap)

  return init_fn, apply_fn


# ---------------------------------------------------------------------------
# Test / introspection helpers
# ---------------------------------------------------------------------------
def pair_grand_resistance(rhat, r, a, eta, *, min_gap=None):
  """Dense per-pair 22x22 grand near-field resistance for a single pair.

  Returns the symmetric ``(22, 22)`` block
  ``[[R_self, R_cross], [R_cross^T-style, R_self]]`` acting on
  ``[g_i (11), g_j (11)]``.  Built by reusing :func:`_build_pair_operators` for
  both edge orientations (i<-j and j<-i).  Intended for unit tests.
  """
  rhat = jnp.asarray(rhat, dtype=REAL_DTYPE)[None, :]
  r = jnp.asarray(r, dtype=REAL_DTYPE).reshape((1,))
  table = nf_table.load_resistance_table()
  scal = nf_table.interpolate_scalars(r, a, table, min_gap=min_gap)
  # Edge i<-j uses rhat (i->j); edge j<-i uses -rhat.
  R_self_ij, R_cross_ij = _build_pair_operators(rhat, scal, a, eta)
  R_self_ji, R_cross_ji = _build_pair_operators(-rhat, scal, a, eta)
  R = jnp.zeros((2 * N_GEN, 2 * N_GEN), dtype=REAL_DTYPE)
  R = R.at[:N_GEN, :N_GEN].set(R_self_ij[0])
  R = R.at[:N_GEN, N_GEN:].set(R_cross_ij[0])
  R = R.at[N_GEN:, N_GEN:].set(R_self_ji[0])
  R = R.at[N_GEN:, :N_GEN].set(R_cross_ji[0])
  return R
