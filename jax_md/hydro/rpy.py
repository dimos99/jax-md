"""Spectral-Ewald RPY mobility implementation.

This module provides functions to build and apply the periodic
Rotne-Prager-Yamakawa (RPY) mobility operator using a split-Ewald
formulation. It combines real-space and wave-space contributions for
efficient hydrodynamic interactions in periodic systems. It supports
deterministic mobility application and stochastic Brownian velocity
sampling.

Real-space contributions are computed using a neighbor list with a cutoff
radius determined. Wave-space contributions are computed on a uniform grid
using FFTs, with parameters chosen to meet user-specified error tolerances.

Reference: Fiore et al., J. Chem. Phys. 146, 124116 (2017).
"""

from typing import Callable, Optional, Sequence, Tuple, Union
import itertools
import math
import warnings
import numpy as np

import jax
import jax.numpy as jnp
from jax import core as jax_core
from jax import config as jax_config

from jax_md import dataclasses, partition
from jax_md.hydro.rpy_wave import (
  WaveSpaceState,
  build_Mw_state,
  choose_theta,
  se_alpha,
  make_reciprocal,
  q_grid,
  k_from_q,
  build_P_modes,
  sinc,
  build_Pdip_modes,
  build_B_modes,
  build_stencils_frac,
  spread,
  gather,
  fft_vec,
  ifft_vec,
)
from jax_md.hydro.rpy_real import (
  RealSpaceState,
  build_Mr_apply,
  sample_mr_sqrt_precond,
  Mr_self,
  current_box_matrix,
  jacobi_from_self,
  Preconditioner,
)
from jax_md.hydro.rpy_moments import (
  N_MOMENTS,
  couplet_to_components,
  components_to_couplet,
  couplet_to_stresslet_torque,
  stresslet_to_couplet,
  torque_to_couplet,
  traceless,
)
from jax_md.hydro.rpy_constrained import make_constrained_solver
from jax_md.hydro.rpy_real_det_dipole import build_Mr_grand_apply, mr_grand_matvec
from jax_md.hydro.rpy_wave_det_dipole import build_Mw_grand_state
from jax_md.hydro.rpy_wave_det_helpers import _validate_cubic_grid
from jax_md.hydro.rpy_wave_stoch import (
    _hermitian_gaussian_modes,
    grand_readout_noise_modes,
)
from jax_md.hydro.rpy_brownian_constrained import (
    grand_jacobi_preconditioner,
    make_constrained_brownian_step,
)

XI_OPT_A = 0.5  # default target for xi * a
REAL_DTYPE = jnp.float64 if jax_config.jax_enable_x64 else jnp.float32 #type: ignore[assignment]
COMPLEX_DTYPE = jnp.complex128 if jax_config.jax_enable_x64 else jnp.complex64 #type: ignore[assignment]


ShearVector = Tuple[float, float, float] # (gamma_xy, gamma_xz, gamma_yz)
ShearVectorSchedule = Callable[[float], Sequence[float]] # function of time


# -----------------------------------------------------------------------------
# Shear normalization and deformation helpers
# -----------------------------------------------------------------------------
def _shear_plane_count(dim: int) -> int:
  """Return the number of independent shear planes for a given dimension."""
  if dim == 2:
    return 1
  if dim == 3:
    return 3
  raise ValueError(f"Unsupported dimensionality for shear estimator: dim={dim}.")


def _as_shear_vector(value: Sequence[float], dim: int, *, label: str) -> ShearVector:
  """Convert a length-3 sequence to a ShearVector, validating zero components for 2D."""
  try:
    gamma = tuple(float(v) for v in value)
  except TypeError as err:
    raise ValueError(f"{label} must be a length-3 sequence (gamma_xy, gamma_xz, gamma_yz).") from err
  if len(gamma) != 3:
    raise ValueError(f"{label} must be length 3; got length {len(gamma)}.")
  if dim == 2:
    tol = 1e-12
    if abs(gamma[1]) > tol or abs(gamma[2]) > tol:
      raise ValueError(
          f"{label} has non-zero xz/yz components for dim=2: "
          f"gamma_xz={gamma[1]}, gamma_yz={gamma[2]}."
      )
  return (gamma[0], gamma[1], gamma[2])


def _deformation_matrix_from_shear(dim: int, gamma: ShearVector) -> jnp.ndarray:
  """Build dimensionless deformation tensor F from shear strains."""
  gamma_xy, gamma_xz, gamma_yz = gamma
  F = jnp.eye(dim, dtype=REAL_DTYPE)
  if dim >= 2:
    F = F.at[0, 1].set(jnp.asarray(gamma_xy, dtype=REAL_DTYPE))
  if dim >= 3:
    F = F.at[0, 2].set(jnp.asarray(gamma_xz, dtype=REAL_DTYPE))
    F = F.at[1, 2].set(jnp.asarray(gamma_yz, dtype=REAL_DTYPE))
  return F


def _normalize_runtime_shear_kwargs(kwargs, dim: int):
  """Reject deprecated dict shear inputs and expand typed shear vectors."""
  result = dict(kwargs)
  gamma = result.get('gamma', None)
  if isinstance(gamma, dict):
    raise ValueError(
        "gamma dict inputs are not supported. Use shear=(gamma_xy, gamma_xz, gamma_yz) "
        "or explicit gamma_xy/gamma_xz/gamma_yz keyword arguments."
    )
  shear = result.pop('shear', None)
  if shear is not None:
    shear_arr = jnp.asarray(shear)
    if shear_arr.shape != (3,):
      raise ValueError("shear must be a length-3 vector (gamma_xy, gamma_xz, gamma_yz).")
    result['gamma_xy'] = shear_arr[0]
    if dim >= 3:
      result['gamma_xz'] = shear_arr[1]
      result['gamma_yz'] = shear_arr[2]
  return result


# -----------------------------------------------------------------------------
# Discrete radius species
# -----------------------------------------------------------------------------
#: Relative tolerance for species grouping, table validation, and matching.
SPECIES_RTOL = 1e-6


def _normalize_radius_table(a, name: str = 'a', *, rtol: float = SPECIES_RTOL):
  """Split ``a`` into ``(reference_radius, table, is_polydisperse)``.

  ``a`` is either a positive scalar (monodisperse) or a one-dimensional table
  of distinct radii, one wave-space shape factor per entry. ``rtol`` sets
  the minimum relative separation of table entries and is also used when
  matching per-particle radii against the table.
  """
  if not math.isfinite(rtol) or rtol < 0.0:
    raise ValueError(f'rtol must be non-negative and finite; got {rtol}.')
  values = np.asarray(a, dtype=np.float64)
  if values.ndim == 0:
    return _check_positive(float(values), name), None, False
  if values.ndim != 1 or values.size == 0:
    raise ValueError(
        f'{name} must be a positive scalar or a non-empty one-dimensional '
        f'table of radii; got an array of shape {values.shape}.')
  if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
    raise ValueError(f'Every radius in {name} must be positive and finite.')
  order = np.argsort(values)
  ordered = values[order]
  if ordered.size > 1:
    duplicate = np.diff(ordered) / ordered[1:] <= rtol
    if np.any(duplicate):
      first = int(np.argmax(duplicate))
      raise ValueError(
          f'{name} entries {ordered[first]!r} and {ordered[first + 1]!r} are '
          f'the same radius to within a relative {rtol:g}. Duplicate '
          f'entries each cost a full set of wave-space FFTs and make the '
          f'radius-to-species assignment ambiguous; merge them into one.')
  return float(values[0]), values, True


def species_from_radii(radii, *, rtol: float = SPECIES_RTOL):
  """Group per-particle radii into a discrete species table.

  Each radius is within a relative distance of ``rtol`` of its species
  representative. Representatives are selected from the input, starting
  with the largest radius and adding the largest remaining radius outside
  that tolerance. Labels select the nearest radius by relative distance,
  just as the initializer does. This prevents small gaps from merging distinct
  sizes. Use this to *build* a table from data; once the table exists,
  prefer passing it to ``build_rpy_mobility`` and handing the per-particle
  radii straight to ``init_fn``, which classifies them against the declared
  table instead of re-deriving it.

  Args:
    radii: One-dimensional array of per-particle radii.
    rtol: Relative tolerance used to group radii.

  Returns:
    ``(species_radii, species)``: the ``(n_species,)`` float table of group
    radii in increasing order, and the ``(n_particles,)`` int32 labels.
  """
  values = np.asarray(radii, dtype=np.float64)
  if values.ndim != 1 or values.size == 0:
    raise ValueError('radii must be a non-empty one-dimensional array.')
  if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
    raise ValueError('Every radius must be positive and finite.')
  if not math.isfinite(rtol) or rtol < 0.0:
    raise ValueError(f'rtol must be non-negative and finite; got {rtol}.')

  ordered = np.sort(values)
  representatives = [ordered[-1]]
  for radius in ordered[-2::-1]:
    representative = representatives[-1]
    # Descending selection uses the larger radius as the denominator, just
    # like the table's duplicate guard. Every input matches a representative,
    # and every pair of representatives passes that guard.
    if (representative - radius) / representative > rtol:
      representatives.append(radius)
  table = np.asarray(representatives[::-1], dtype=np.float64)
  n_species = int(table.size)
  species = _species_from_declared_table(values, table, values.size, rtol=rtol)

  if n_species > 1 and n_species * 2 >= values.size:
    warnings.warn(
        f'species_from_radii found {n_species} species among '
        f'{values.size} particles. The wave-space cost grows roughly linearly '
        f'in the species count, so a near-continuous size distribution should '
        f'be binned onto a coarser table before use.',
        UserWarning,
        stacklevel=2,
    )
  return table, species


def _species_from_declared_table(radii, table, n_particles, *, rtol):
  """Assign radii to the nearest table entry by relative distance."""
  values = np.asarray(radii, dtype=np.float64)
  if values.shape != (n_particles,):
    raise ValueError(
        f'radii must have shape ({n_particles},); got {values.shape}.')
  if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
    raise ValueError('Every radius must be positive and finite.')
  nearest = np.zeros(values.shape, dtype=np.int64)
  best = np.abs(values - table[0]) / table[0]
  for label in range(1, table.size):
    distance = np.abs(values - table[label]) / table[label]
    closer = distance < best
    nearest = np.where(closer, label, nearest)
    best = np.where(closer, distance, best)
  unmatched = best > rtol
  if np.any(unmatched):
    first = int(np.argmax(unmatched))
    raise ValueError(
        f'radii[{first}] = {values[first]!r} matches no entry of the species '
        f'table {table.tolist()} to within a relative {rtol:g} (nearest is '
        f'{table[nearest[first]]!r}). Radii passed to init_fn are classified '
        f'against the table declared when the mobility was built; pass the '
        f'table as a= to build_rpy_mobility, or raise species_rtol if this '
        f'gap is round-off rather than a genuinely different size.')
  return nearest.astype(np.int32)


def _validate_species_labels(species, n_particles, n_species):
  """Validate explicit integer species labels."""
  labels = np.asarray(species)
  if labels.shape != (n_particles,):
    raise ValueError(
        f'species must have shape ({n_particles},); got {labels.shape}.')
  if not np.all(np.isfinite(labels)):
    raise ValueError('Every species label must be a finite integer.')
  if np.any(labels != labels.astype(np.int32)):
    raise ValueError('Species labels must be integers.')
  labels = labels.astype(np.int32)
  if np.any(labels < 0) or np.any(labels >= n_species):
    raise ValueError(f'Species labels must lie in [0, {n_species}).')
  return labels


def _warn_unused_species(species, n_species):
  """Warn about configured species with no particles in this configuration."""
  unused = sorted(set(range(n_species)) - set(np.unique(species).tolist()))
  if unused:
    warnings.warn(
        f'Radius-table entries {unused} have no particles in this '
        f'configuration. The mobility is still correct, but each unused entry '
        f'costs a full set of wave-space FFTs; drop it from the table to '
        f'avoid the work.',
        UserWarning,
        stacklevel=3,
    )


# -----------------------------------------------------------------------------
# Fiore-style estimator bounds and parameter-selection helpers
# -----------------------------------------------------------------------------
def quadrature_lambda_from_deformation(F: jnp.ndarray) -> float:
  """Return max eigenvalue of F^T F used in deformed-grid quadrature bounds."""
  F = jnp.asarray(F, dtype=REAL_DTYPE)
  if F.ndim != 2 or F.shape[0] != F.shape[1]:
    raise ValueError("Deformation tensor F must be square.")
  lam = float(jnp.max(jnp.linalg.eigvalsh(F.T @ F)))
  if lam <= 0.0 or not math.isfinite(lam):
    raise ValueError(f"Invalid deformation eigenvalue lambda_max={lam}.")
  return lam


def _max_quadrature_lambda_from_shear(
    shear_schedule: ShearVectorSchedule,
    dim: int,
    *,
    shear_t_bounds: Optional[Tuple[float, float]],
    shear_remap: bool,
    shear_planes: Optional[Sequence[str]] = None,
) -> float:
  """Compute exact quadrature deformation penalty from shear schedule assumptions."""
  n_planes = _shear_plane_count(dim)

  def gamma_at(t: float, label: str) -> ShearVector:
    return _as_shear_vector(shear_schedule(float(t)), dim, label=label)

  if shear_remap:
    # Sampling cannot establish that a callable is identically zero on a
    # plane. Use declared activity, or conservatively bound every plane.
    plane_names = ('xy', 'xz', 'yz')[:n_planes]
    active_components = tuple(
        i for i, name in enumerate(plane_names)
        if shear_planes is None or name in shear_planes)

    lambda_max = 1.0
    for signs in itertools.product((-0.5, 0.5), repeat=len(active_components)):
      gamma = [0.0, 0.0, 0.0]
      for idx, sign in zip(active_components, signs):
        gamma[idx] = sign
      F = _deformation_matrix_from_shear(dim, (gamma[0], gamma[1], gamma[2]))
      lambda_max = max(lambda_max, quadrature_lambda_from_deformation(F))
    return lambda_max

  if shear_t_bounds is None:
    raise ValueError("shear_t_bounds=(t0, t1) is required when shear_schedule is provided with shear_remap=False.")
  t0, t1 = float(shear_t_bounds[0]), float(shear_t_bounds[1])
  if not math.isfinite(t0) or not math.isfinite(t1):
    raise ValueError("shear_t_bounds entries must be finite.")
  if t1 < t0:
    raise ValueError("shear_t_bounds must satisfy t1 >= t0.")

  tm = 0.5 * (t0 + t1)
  gamma0 = gamma_at(t0, "shear_schedule(t0)")
  gamma1 = gamma_at(t1, "shear_schedule(t1)")
  gamma_mid = gamma_at(tm, "shear_schedule(midpoint)")

  plane_names = ('xy',) if dim == 2 else ('xy', 'xz', 'yz')
  for idx, plane in enumerate(plane_names):
    g0 = float(gamma0[idx])
    g1 = float(gamma1[idx])
    gm = float(gamma_mid[idx])
    if not (math.isfinite(g0) and math.isfinite(g1) and math.isfinite(gm)):
      raise ValueError(f"Non-finite shear value encountered on plane '{plane}'.")
    g_affine = 0.5 * (g0 + g1)
    tol = max(1e-10, 1e-8 * max(abs(g0), abs(g1), abs(gm), 1.0))
    if abs(gm - g_affine) > tol:
      raise ValueError(
          f"shear_schedule for plane '{plane}' is not affine on [{t0}, {t1}] "
          f"(midpoint check failed: gm={gm}, expected={g_affine})."
      )
  F0 = _deformation_matrix_from_shear(dim, gamma0)
  F1 = _deformation_matrix_from_shear(dim, gamma1)
  return max(
      quadrature_lambda_from_deformation(F0),
      quadrature_lambda_from_deformation(F1),
  )


@dataclasses.dataclass
class RpyParameterDiagnostics:
  sigma_min: float
  lattice_extent: int
  L_mean: float
  L_max: float
  eps_r_target: float
  eps_w_target: float
  eps_q_target: float
  eps_r_est: float
  eps_w_est: float
  eps_q_est: float
  quadrature_lambda_max: float
  quadrature_safety_nodes: int
  shear_remap: bool
  shear_schedule_provided: bool
  N: int
  phi: float
  d_f: float
  n_iter: int


@dataclasses.dataclass
class RpyParameterEstimate:
  xi: float
  P: int
  M: int
  grid_shape: Tuple[int, int, int]
  rcut: float
  kcut: float
  theta: float
  m: float
  lattice_extent: int
  #: Surface-gap cutoff, set only when the estimate was made for a radius
  #: table. It is ``None`` for a single radius, where Fiore's bound is an
  #: absolute centre-to-centre cutoff with no surface-gap counterpart.
  #: ``rcut`` is always populated, so prefer it (or ``as_builder_kwargs``)
  #: when handing an estimate to the builder.
  delta_cut: Optional[float] = None
  diagnostics: Optional[RpyParameterDiagnostics] = None

  def as_builder_kwargs(self) -> dict:
    """Builder keyword arguments implied by this estimate.

    Round-trips an estimate into ``build_rpy_mobility`` or the ``simulate``
    RPY integrators without transcribing fields by hand::

        estimate = rpy.estimate_rpy_params(1e-4, box, a, N, phi)
        init_fn, apply_fn = rpy.build_rpy_mobility(
            space_fns, a=a, eta=eta, **estimate.as_builder_kwargs())

    ``rcut`` is emitted as the absolute centre-to-centre cutoff, which means
    the same thing for a single radius and for a table.
    """
    Mx, My, Mz = self.grid_shape
    return {
        'xi': float(self.xi),
        'rcut': float(self.rcut),
        'P': int(self.P),
        'Mx': int(Mx),
        'My': int(My),
        'Mz': int(Mz),
        'theta': float(self.theta),
        'lattice_extent': int(self.lattice_extent),
    }


# -----------------------------------------------------------------------------
# Estimator internals and public estimator
# -----------------------------------------------------------------------------
def _quadrature_error_bound(P: int, quadrature_lambda_max: float = 1.0) -> Tuple[float, float]:
  """Quadrature error bound ε_q and Gaussian width m (Fiore 2017, Sec. II.C).

  Uses the spectral Ewald choice m = sqrt(pi P), consistent with the
  theta-selection in `choose_theta`, with deformation penalty lambda_max from
  Fiore & Swan (2018) Eq. (55).
  """
  quadrature_lambda_max = float(quadrature_lambda_max)
  if quadrature_lambda_max <= 0.0 or not math.isfinite(quadrature_lambda_max):
    raise ValueError(f"quadrature_lambda_max must be positive and finite; got {quadrature_lambda_max}.")
  P = int(P)
  m = math.sqrt(math.pi * float(P))
  term1 = math.exp(-0.5 * math.pi * float(P) / quadrature_lambda_max)
  term2 = math.erfc(m / math.sqrt(2.0 * quadrature_lambda_max))
  return term1 + term2, m


def _epsilon_k_bound(kcut: float, xi: float, a: float) -> float:
  """Wave-space truncation bound ε_k from Fiore 2017, Eq. (28)."""
  kcut = float(kcut)
  xi = float(xi)
  a = float(a)
  if kcut <= 0.0 or xi <= 0.0 or a <= 0.0:
    return float('inf')
  exp_term = math.exp(-(kcut * kcut) / (4.0 * xi * xi))
  erfc_term = math.erfc(kcut / (2.0 * xi))
  num = 4.0 * exp_term / kcut - math.sqrt(math.pi) * erfc_term / xi
  eps = num / (2.0 * math.pi * a)
  return max(0.0, eps)


def _select_kcut(xi: float, a: float, eps_w: float) -> float:
  """Choose k_cut so that ε_k <= eps_w using Eq. (28) bound."""
  eps_w = float(max(eps_w, 1e-16))
  # Start with the Hasimoto truncation bound: eps ~ exp(-k^2/4xi^2)
  k_guess = 2.0 * float(xi) * math.sqrt(max(1e-16, math.log(1.0 / eps_w)))
  k_high = max(k_guess, 1e-6)
  if _epsilon_k_bound(k_high, xi, a) <= eps_w:
    return k_high
  # Increase until bound satisfied.
  for _ in range(40):
    k_high *= 1.5
    if _epsilon_k_bound(k_high, xi, a) <= eps_w:
      break
  # Binary search for a tight bound.
  k_low = 0.0
  for _ in range(60):
    k_mid = 0.5 * (k_low + k_high)
    if _epsilon_k_bound(k_mid, xi, a) > eps_w:
      k_low = k_mid
    else:
      k_high = k_mid
  return k_high


def _select_P_and_m(
    eps_q: float,
    quadrature_lambda_max: float = 1.0,
    quadrature_safety_nodes: int = 0,
) -> Tuple[int, float, float]:
  """Choose the smallest integer P with ε_q <= eps_q."""
  eps_q = float(max(eps_q, 1e-16))
  quadrature_safety_nodes = int(quadrature_safety_nodes)
  if quadrature_safety_nodes < 0:
    raise ValueError("quadrature_safety_nodes must be >= 0.")
  P = 4
  err, m = _quadrature_error_bound(P, quadrature_lambda_max=quadrature_lambda_max)
  while err > eps_q and P < 64:
    P += 1
    err, m = _quadrature_error_bound(P, quadrature_lambda_max=quadrature_lambda_max)
  if quadrature_safety_nodes:
    P += quadrature_safety_nodes
    err, m = _quadrature_error_bound(P, quadrature_lambda_max=quadrature_lambda_max)
  return P, m, err


def _validate_estimator_inputs(
    tol: float,
    A: jnp.ndarray,
    a: float,
    error_split: Tuple[float, float, float],
) -> Tuple[float, jnp.ndarray, int, Tuple[float, float, float]]:
  tol = float(tol)
  A = jnp.asarray(A, dtype=REAL_DTYPE)
  if tol <= 0.0:
    raise ValueError("tol must be positive.")
  if a <= 0.0:
    raise ValueError("a must be positive.")
  if A.ndim != 2 or A.shape[0] != A.shape[1]:
    raise ValueError("A must be a square 2D box matrix.")

  split_r, split_w, split_q = error_split
  if split_r <= 0 or split_w <= 0 or split_q <= 0:
    raise ValueError("error_split entries must be positive.")
  split_sum = split_r + split_w + split_q
  if split_sum > 1.0 + 1e-12:
    raise ValueError("error_split entries must sum to <= 1.")

  return tol, A, int(A.shape[0]), (float(split_r), float(split_w), float(split_q))


def _compute_box_scales(A: jnp.ndarray) -> Tuple[float, float, float, float]:
  L_cols = jnp.linalg.norm(A, axis=0)
  L_max = float(jnp.max(L_cols))
  L_mean = float(jnp.mean(L_cols))
  sigma_vals = jnp.linalg.svd(A, compute_uv=False)
  sigma_min = float(jnp.min(sigma_vals))
  safe_sigma = max(sigma_min, 1e-12)
  return L_max, L_mean, sigma_min, safe_sigma


def _compute_xi_candidate(
    *,
    xi_override: Optional[float],
    a: float,
    N: int,
    phi: float,
    d_f: float,
    n_iter: int,
    C_R: float,
    C_W: float,
) -> float:
  if xi_override is not None:
    xi = float(xi_override)
  else:
    if phi > 0.0 and N > 1 and d_f > 0.0:
      # Fiore (2017) Eq. (23) gives the cost-optimal *dimensionless* group
      # (xi*a)*, since both the real- and wave-space operation counts depend
      # on lengths only through xi*a (the paper nondimensionalizes lengths by
      # the radius, i.e. a = 1). Divide by a to recover xi* itself, which
      # scales as 1/a — consistent with the xi*a -> XI_OPT_A fallback below.
      xi_a = (3.0 * C_W * math.log(float(N)) /
              (C_R * float(d_f) * float(n_iter) * float(phi) ** 2)) ** (
                  -1.0 / (float(d_f) + 3.0))
      xi = xi_a / float(a)
    else:
      xi = float(XI_OPT_A / a)
  if xi <= 0.0 or not math.isfinite(xi):
    raise ValueError(f"xi must be positive; got xi={xi}.")
  return xi


def _compute_error_targets(
    tol: float,
    error_split: Tuple[float, float, float],
) -> Tuple[float, float, float]:
  split_r, split_w, split_q = error_split
  eps_r = max(tol * split_r, 1e-16)
  eps_w = max(tol * split_w, 1e-16)
  eps_q = max(tol * split_q, 1e-16)
  return eps_r, eps_w, eps_q


def _compute_wave_grid_selection(
    *,
    xi: float,
    a: float,
    eps_w: float,
    P: int,
    L_max: float,
    m: float,
) -> Tuple[float, int, float]:
  kcut = _select_kcut(xi, a, eps_w)
  # FFT grid size from kcut: k_max ≈ π M / L.
  M_est = int(math.ceil(kcut * L_max / math.pi))
  M = max(M_est, P, 8)
  if M % 2 != 0:
    M += 1
  theta = float(choose_theta(P, xi, M, m=m))
  return kcut, M, theta


def _build_parameter_diagnostics(
    *,
    sigma_min: float,
    lattice_extent: int,
    L_mean: float,
    L_max: float,
    eps_r: float,
    eps_w: float,
    eps_q: float,
    rcut: float,
    kcut: float,
    xi: float,
    a: float,
    eps_q_est: float,
    quadrature_lambda_max: float,
    quadrature_safety_nodes: int,
    shear_remap: bool,
    shear_schedule_provided: bool,
    N: int,
    phi: float,
    d_f: float,
    n_iter: int,
) -> RpyParameterDiagnostics:
  eps_w_est = _epsilon_k_bound(kcut, xi, a)
  eps_r_est = math.exp(-(xi * rcut) ** 2)
  return RpyParameterDiagnostics(
      sigma_min=float(sigma_min),
      lattice_extent=int(lattice_extent),
      L_mean=float(L_mean),
      L_max=float(L_max),
      eps_r_target=float(eps_r),
      eps_w_target=float(eps_w),
      eps_q_target=float(eps_q),
      eps_r_est=float(eps_r_est),
      eps_w_est=float(eps_w_est),
      eps_q_est=float(eps_q_est),
      quadrature_lambda_max=float(quadrature_lambda_max),
      quadrature_safety_nodes=int(quadrature_safety_nodes),
      shear_remap=bool(shear_remap),
      shear_schedule_provided=bool(shear_schedule_provided),
      N=int(N),
      phi=float(phi),
      d_f=float(d_f),
      n_iter=int(n_iter),
  )


def estimate_rpy_params(tol: float,
                        A: jnp.ndarray,
                        a: Union[float, Sequence[float]],
                        N: int,
                        phi: float,
                        *,
                        species_counts: Optional[Sequence[int]] = None,
                        a_ref: Optional[float] = None,
                        species_rtol: float = SPECIES_RTOL,
                        xi_override: Optional[float] = None,
                        d_f: float = 3.0,
                        n_iter: int = 10,
                        C_R: float = 1.0,
                        C_W: float = 1.0,
                        error_split: Tuple[float, float, float] = (1.0 / 3.0,
                                                                  1.0 / 3.0,
                                                                  1.0 / 3.0),
                        shear_vector_schedule: Optional[ShearVectorSchedule] = None,
                        shear_t_bounds: Optional[Tuple[float, float]] = None,
                        shear_remap: bool = False,
                        shear_planes: Optional[Sequence[str]] = None,
                        quadrature_safety_nodes: int = 1,
                        notes: bool = False) -> RpyParameterEstimate:
  """Fiore (2017) parameter estimator for split-Ewald RPY.

  Uses the paper's decoupled error bounds to choose the real-space cutoff
  (rcut), wave-space cutoff (kcut), and quadrature parameters (P, m), with
  the default spectral Ewald choice m = sqrt(pi P). When xi is not provided,
  the asymptotic optimal xi* from Eq. (23) is used with implementation
  constants set to unity; for dilute/underspecified cases, xi is set by
  xi * a ≈ 0.5 (Fiore 2017, Fig. 4/Table I).

  For discrete polydispersity pass a table of radii as ``a``. ``a_ref``
  optionally overrides the radius used by the xi cost heuristic; otherwise the
  (optionally population-weighted) cubic-mean radius is used. The minimum
  radius controls the conservative wave-space error bound, while the maximum
  controls the global real-space neighbor cutoff.

  With a shear schedule and ``shear_remap=True``, ``shear_planes`` declares
  all planes that can be nonzero (e.g. ``('xy',)``). Each is bounded over
  remapped strains [-0.5, 0.5], independently of the schedule's time dependence.
  Omission conservatively enables every plane supported by the box dimension.
  An empty tuple declares no shear. The caller must ensure undeclared planes
  remain zero. This option requires a schedule and remapping; without a
  schedule, the undeformed bound is used.

  Returns:
    RpyParameterEstimate with xi/P/M/rcut/kcut/theta/m and lattice extent.
    Feed it straight to the builder with ``**estimate.as_builder_kwargs()``.
  """
  tuning_radius, radii_np, species_mode = _normalize_radius_table(
      a, rtol=species_rtol)
  if species_mode:
    if species_counts is None:
      weights = np.ones_like(radii_np)
    else:
      counts_np = np.asarray(species_counts)
      if counts_np.shape != radii_np.shape:
        raise ValueError('species_counts must have the same shape as a.')
      if (not np.all(np.isfinite(counts_np)) or np.any(counts_np <= 0) or
          np.any(counts_np != counts_np.astype(np.int64))):
        raise ValueError('species_counts must contain positive integers.')
      if int(np.sum(counts_np)) != int(N):
        raise ValueError('species_counts must sum to N.')
      weights = counts_np.astype(np.float64)
    default_ref = float(
        (np.sum(weights * radii_np ** 3) / np.sum(weights)) ** (1.0 / 3.0))
    tuning_radius = default_ref if a_ref is None else _check_positive(a_ref, 'a_ref')
    error_radius = float(np.min(radii_np))
    max_radius = float(np.max(radii_np))
    species_count = int(radii_np.size)
  else:
    if species_counts is not None or a_ref is not None:
      raise ValueError(
          'species_counts and a_ref need a radius table; pass a=[r0, r1, ...].')
    error_radius = tuning_radius
    max_radius = tuning_radius
    species_count = 1

  tol, A, dim, split = _validate_estimator_inputs(
      tol,
      A,
      tuning_radius,
      error_split,
  )
  L_max, L_mean, sigma_min, safe_sigma = _compute_box_scales(A)
  if shear_planes is not None:
    if shear_vector_schedule is None or not shear_remap:
      raise ValueError('shear_planes requires a shear schedule and shear_remap=True.')
    allowed_planes = ('xy',) if dim == 2 else ('xy', 'xz', 'yz')
    if isinstance(shear_planes, str):
      raise ValueError("shear_planes must be a sequence of plane names, e.g. ('xy',).")
    shear_planes = tuple(shear_planes)
    if any(plane not in allowed_planes for plane in shear_planes):
      raise ValueError(f'shear_planes must contain only {allowed_planes} for dim={dim}.')
    if len(set(shear_planes)) != len(shear_planes):
      raise ValueError('shear_planes must not contain duplicates.')
  xi = _compute_xi_candidate(
      xi_override=xi_override,
      a=tuning_radius,
      N=N,
      phi=phi,
      d_f=d_f,
      n_iter=n_iter,
      C_R=C_R,
      C_W=C_W * species_count,
  )
  eps_r, eps_w, eps_q = _compute_error_targets(tol, split)

  delta_cut = math.sqrt(math.log(1.0 / eps_r)) / xi
  # TODO: Validate a tighter radius-dependent cutoff estimate: the scalar
  # cutoff can miss the error target, while adding 2*a can over-resolve it.
  rcut = 2.0 * max_radius + delta_cut if species_mode else delta_cut
  lattice_extent = int(math.ceil(2.0 * rcut / safe_sigma))

  if shear_vector_schedule is None:
    quadrature_lambda_max = 1.0
  else:
    quadrature_lambda_max = _max_quadrature_lambda_from_shear(
        shear_vector_schedule,
        dim,
        shear_t_bounds=shear_t_bounds,
        shear_remap=shear_remap,
        shear_planes=shear_planes,
    )

  P, m, eps_q_est = _select_P_and_m(
      eps_q,
      quadrature_lambda_max=quadrature_lambda_max,
      quadrature_safety_nodes=quadrature_safety_nodes,
  )

  kcut, M, theta = _compute_wave_grid_selection(
      xi=xi,
      a=error_radius,
      eps_w=eps_w,
      P=P,
      L_max=L_max,
      m=m,
  )

  diagnostics = None

  if notes:
    diagnostics = _build_parameter_diagnostics(
        sigma_min=sigma_min,
        lattice_extent=lattice_extent,
        L_mean=L_mean,
        L_max=L_max,
        eps_r=eps_r,
        eps_w=eps_w,
        eps_q=eps_q,
        rcut=delta_cut,
        kcut=kcut,
        xi=xi,
        a=error_radius,
        eps_q_est=eps_q_est,
        quadrature_lambda_max=quadrature_lambda_max,
        quadrature_safety_nodes=quadrature_safety_nodes,
        shear_remap=shear_remap,
        shear_schedule_provided=shear_vector_schedule is not None,
        N=N,
        phi=phi,
        d_f=d_f,
        n_iter=n_iter,
    )

  return RpyParameterEstimate(
      xi=float(xi),
      P=int(P),
      M=int(M),
      grid_shape=(int(M), int(M), int(M)),
      rcut=float(rcut),
      kcut=float(kcut),
      theta=float(theta),
      m=float(m),
      lattice_extent=int(lattice_extent),
      diagnostics=diagnostics,
      delta_cut=float(delta_cut) if species_mode else None,
  )


# -----------------------------------------------------------------------------
# RPY operator state and mobility-construction helpers
# -----------------------------------------------------------------------------
def _check_xi(xi: float) -> float:
  """Validate xi is positive."""
  xi_float = float(xi)
  if xi_float <= 0.0:
    raise ValueError(
        f"xi must be positive; got xi={xi_float}."
    )
  return xi_float


def _check_positive(value: float, name: str) -> float:
  """Validate a scalar physical parameter is positive and finite."""
  value_float = float(value)
  if not math.isfinite(value_float) or value_float <= 0.0:
    raise ValueError(f"{name} must be positive and finite; got {name}={value_float}.")
  return value_float


@dataclasses.dataclass
class RpyState:
  real: RealSpaceState
  wave: WaveSpaceState
  preconditioner: Optional[Preconditioner] = dataclasses.field(
      default=None, metadata={'static': True}
  )


@dataclasses.dataclass
class _WaveStaticFactors:
  Mx: int
  My: int
  Mz: int
  P_support: int
  alpha_eff: float
  Ngrid: jnp.ndarray
  QX: jnp.ndarray
  QY: jnp.ndarray
  QZ: jnp.ndarray
  deconv: jnp.ndarray


def _resolve_rcut(xi: float, rcut: Optional[float]) -> float:
  if rcut is not None:
    return float(rcut)
  target_epsR = 1e-6
  return float((1.0 / xi) * jnp.sqrt(jnp.log(1.0 / target_epsR)))


def _resolve_wave_grid(
    Mgrid: Optional[int],
    Mx: Optional[int],
    My: Optional[int],
    Mz: Optional[int],
    P: Optional[int],
) -> Tuple[int, int, int, int]:
  grid_default = Mgrid
  Mx_ = Mx if Mx is not None else grid_default
  My_ = My if My is not None else grid_default
  Mz_ = Mz if Mz is not None else grid_default
  if Mx_ is None or My_ is None or Mz_ is None:
    raise ValueError('Specify Mgrid or Mx/My/Mz to size the wave-space grid.')
  P_ = 16 if P is None else int(P)
  Mx_, My_, Mz_ = int(Mx_), int(My_), int(Mz_)
  _validate_cubic_grid(Mx_, My_, Mz_)
  return Mx_, My_, Mz_, P_


def _resolve_preconditioner(
    preconditioner: Optional[Preconditioner],
    *,
    a: float,
    xi: float,
    eta: float,
) -> Preconditioner:
  if preconditioner is not None:
    return preconditioner
  self_coeff = float((1.0 / (6.0 * jnp.pi * eta * a)) * Mr_self(a, xi))
  return jacobi_from_self(self_coeff)


def _prepare_wave_static_factors(
    *,
    xi: float,
    theta: Optional[float],
    Mx: int,
    My: int,
    Mz: int,
    P_support: int,
) -> _WaveStaticFactors:
  if theta is None:
    M_eff = (Mx + My + Mz) / 3.0
    theta_eff = float(choose_theta(P_support, xi, M_eff))
  else:
    theta_eff = float(theta)
  alpha_eff = float(se_alpha(xi, theta_eff))
  alpha_arr = jnp.asarray(alpha_eff, dtype=REAL_DTYPE)
  QX, QY, QZ = q_grid(Mx, My, Mz)
  Q2 = QX * QX + QY * QY + QZ * QZ
  Ngrid = jnp.asarray(Mx * My * Mz, dtype=REAL_DTYPE)
  deconv_pref = (alpha_arr / jnp.pi) ** 3 / (Ngrid ** 2)
  deconv = deconv_pref * jnp.exp(2.0 * (jnp.pi ** 2) * Q2 / alpha_arr)
  return _WaveStaticFactors(
      Mx=Mx,
      My=My,
      Mz=Mz,
      P_support=P_support,
      alpha_eff=alpha_eff,
      Ngrid=Ngrid,
      QX=QX,
      QY=QY,
      QZ=QZ,
      deconv=deconv,
  )


def _apply_wave_exact(
    *,
    static: _WaveStaticFactors,
    current_box: jnp.ndarray,
    positions_frac: jnp.ndarray,
    forces: jnp.ndarray,
    a: float,
    xi: float,
    eta: float,
    species: Optional[jnp.ndarray] = None,
    species_radii: Optional[jnp.ndarray] = None,
    key_wave: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
  """Exact wave-space operator and optional stochastic sample under the live box."""
  box = jnp.asarray(current_box, dtype=REAL_DTYPE)
  positions_frac = jnp.asarray(positions_frac, dtype=REAL_DTYPE)
  forces = jnp.asarray(forces, dtype=REAL_DTYPE)

  Brecip = make_reciprocal(box)
  k, K, K2 = k_from_q(static.QX, static.QY, static.QZ, Brecip)
  V_box = jnp.linalg.det(box)
  sigma_inv = static.Ngrid / V_box
  Pshape = build_P_modes(K, a)
  Bfluid, Bhalf = build_B_modes(k, K, K2, xi, eta, V_box, static.deconv)

  st = build_stencils_frac(
      positions_frac,
      static.Mx,
      static.My,
      static.Mz,
      static.P_support,
      static.alpha_eff,
  )
  if species is None or species_radii is None:
    force_grid = spread(forces, st, static.Mx, static.My, static.Mz)
    force_q = fft_vec(sigma_inv * force_grid)
    shaped_force_q = Pshape[..., None] * force_q
  else:
    species = jnp.asarray(species, dtype=jnp.int32)
    species_radii = jnp.asarray(species_radii, dtype=REAL_DTYPE)
    shaped_force_q = jnp.zeros(
        (static.Mx, static.My, static.Mz, 3), dtype=COMPLEX_DTYPE)
    for species_id in range(species_radii.shape[0]):
      member = species == species_id
      force_grid = spread(
          jnp.where(member[:, None], forces, 0.0), st,
          static.Mx, static.My, static.Mz)
      force_q = fft_vec(sigma_inv * force_grid)
      shape_s = sinc(K * species_radii[species_id])
      shaped_force_q = shaped_force_q + shape_s[..., None] * force_q
  BP_force_q = jnp.einsum('...ij,...j->...i', Bfluid, shaped_force_q)
  if species is None or species_radii is None:
    velocities = V_box * gather(
        ifft_vec(Pshape[..., None] * BP_force_q), st,
        static.Mx, static.My, static.Mz)
  else:
    velocities = jnp.zeros_like(forces)
    for species_id in range(species_radii.shape[0]):
      shape_s = sinc(K * species_radii[species_id])
      gathered = gather(
          ifft_vec(shape_s[..., None] * BP_force_q), st,
          static.Mx, static.My, static.Mz)
      velocities = velocities + jnp.where(
          (species == species_id)[:, None], V_box * gathered, 0.0)

  if key_wave is None:
    return velocities, None

  Bhalf_complex = jnp.asarray(Bhalf, dtype=COMPLEX_DTYPE)
  draw = _hermitian_gaussian_modes(
      key_wave,
      (static.Mx, static.My, static.Mz, 3),
  )
  modes_q = jnp.einsum('...ij,...j->...i', Bhalf_complex, draw)
  if species is None or species_radii is None:
    vel_noise = gather(
        ifft_vec(Pshape[..., None] * modes_q), st,
        static.Mx, static.My, static.Mz)
  else:
    vel_noise = jnp.zeros_like(forces)
    for species_id in range(species_radii.shape[0]):
      shape_s = sinc(K * species_radii[species_id])
      gathered = gather(
          ifft_vec(shape_s[..., None] * modes_q), st,
          static.Mx, static.My, static.Mz)
      vel_noise = vel_noise + jnp.where(
          (species == species_id)[:, None], gathered, 0.0)
  noise_scale = jnp.sqrt(sigma_inv * static.Ngrid)
  wave_noise = noise_scale * (jnp.sqrt(V_box) * vel_noise)
  return velocities, wave_noise


def _apply_wave_exact_grand(
    *,
    static: _WaveStaticFactors,
    current_box: jnp.ndarray,
    positions_frac: jnp.ndarray,
    forces: jnp.ndarray,
    couplets: jnp.ndarray,
    a: float,
    xi: float,
    eta: float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Exact grand wave-space operator under the live box."""
  box = jnp.asarray(current_box, dtype=REAL_DTYPE)
  positions_frac = jnp.asarray(positions_frac, dtype=REAL_DTYPE)
  forces = jnp.asarray(forces, dtype=REAL_DTYPE)
  couplets = traceless(jnp.asarray(couplets, dtype=REAL_DTYPE))

  Brecip = make_reciprocal(box)
  k, K, K2 = k_from_q(static.QX, static.QY, static.QZ, Brecip)
  V_box = jnp.linalg.det(box)
  sigma_inv = static.Ngrid / V_box
  Pshape = build_P_modes(K, a)
  Pdip = build_Pdip_modes(K, a)
  Bfluid, _ = build_B_modes(k, K, K2, xi, eta, V_box, static.deconv)

  st = build_stencils_frac(
      positions_frac,
      static.Mx,
      static.My,
      static.Mz,
      static.P_support,
      static.alpha_eff,
  )
  moments = jnp.concatenate([forces, couplet_to_components(couplets)], axis=-1)
  moment_grid = sigma_inv * spread(moments, st, static.Mx, static.My, static.Mz)
  moment_q = fft_vec(moment_grid)
  Fq = moment_q[..., :3]
  Cq = components_to_couplet(moment_q[..., 3:N_MOMENTS])

  fq = (Pshape[..., None] * Fq -
        1j * Pdip[..., None] * jnp.einsum('...mn,...n->...m', Cq, k))
  uq = jnp.einsum('...ij,...j->...i', Bfluid, fq)
  Uq = Pshape[..., None] * uq
  Dq = 1j * Pdip[..., None, None] * jnp.einsum('...i,...j->...ij', uq, k)

  out_q = jnp.concatenate([Uq, couplet_to_components(Dq)], axis=-1)
  out_grid = ifft_vec(out_q)
  out = V_box * gather(out_grid, st, static.Mx, static.My, static.Mz)
  velocities = out[..., :3]
  gradients = components_to_couplet(out[..., 3:N_MOMENTS])
  return velocities, traceless(gradients)


def _sample_wave_grand_noise(
    *,
    static: _WaveStaticFactors,
    current_box: jnp.ndarray,
    positions_frac: jnp.ndarray,
    key_wave: jax.Array,
    a: float,
    xi: float,
    eta: float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Grand wave-space sqrt sample under the live box (covariance M^(w)_grand).

  Live-box counterpart of ``rpy_wave_stoch.build_Mw_grand_sqrt_sampler``:
  per-box ``Pshape``/``Pdip``/``Bhalf`` are rebuilt exactly as in
  ``_apply_wave_exact_grand`` and the readout adjoint
  ``[Pshape uq ; +i Pdip uq (x) k]`` is applied to ``Bhalf @ xi`` with
  Hermitian Gaussian grid noise, so the gathered pair is real-valued with
  joint covariance M^(w)_grand.
  """
  box = jnp.asarray(current_box, dtype=REAL_DTYPE)
  positions_frac = jnp.asarray(positions_frac, dtype=REAL_DTYPE)

  Brecip = make_reciprocal(box)
  k, K, K2 = k_from_q(static.QX, static.QY, static.QZ, Brecip)
  V_box = jnp.linalg.det(box)
  sigma_inv = static.Ngrid / V_box
  Pshape = build_P_modes(K, a)
  Pdip = build_Pdip_modes(K, a)
  _, Bhalf = build_B_modes(k, K, K2, xi, eta, V_box, static.deconv)

  st = build_stencils_frac(
      positions_frac,
      static.Mx,
      static.My,
      static.Mz,
      static.P_support,
      static.alpha_eff,
  )
  Bhalf_complex = jnp.asarray(Bhalf, dtype=COMPLEX_DTYPE)
  out_q = grand_readout_noise_modes(
      key_wave, Pshape=Pshape, Pdip=Pdip, k=k, Bhalf_complex=Bhalf_complex,
      Mx=static.Mx, My=static.My, Mz=static.Mz)
  out_grid = ifft_vec(out_q)
  noise_scale = jnp.sqrt(sigma_inv * static.Ngrid)
  out = noise_scale * (jnp.sqrt(V_box) *
                       gather(out_grid, st, static.Mx, static.My, static.Mz))
  U_half = out[..., :3]
  D_half = traceless(components_to_couplet(out[..., 3:N_MOMENTS]))
  return U_half, D_half


def _compose_next_state(
    *,
    real_state: RealSpaceState,
    wave_state: WaveSpaceState,
    preconditioner: Optional[Preconditioner],
) -> RpyState:
  return RpyState(
      real=real_state,
      wave=wave_state,
      preconditioner=preconditioner,
  )


# -----------------------------------------------------------------------------
# Brownian sampling helpers (shared by apply_fn and brownian_increment)
# -----------------------------------------------------------------------------
def _sample_real_space_noise(
    *,
    key_real: jax.Array,
    real_state: RealSpaceState,
    positions_frac: jnp.ndarray,
    state_preconditioner: Optional[Preconditioner],
    mr_iters: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  return sample_mr_sqrt_precond(
      key_real,
      real_state,
      positions_frac,
      precond=state_preconditioner,
      iters=mr_iters,
      return_info=True,
  )


def _combine_brownian_noise(
    *,
    real_noise: jnp.ndarray,
    wave_noise: jnp.ndarray,
    kT: float,
    dt: float,
) -> jnp.ndarray:
  return jnp.sqrt(2.0 * kT * dt) * (real_noise + wave_noise)


# -----------------------------------------------------------------------------
# Public mobility builder
# -----------------------------------------------------------------------------
def build_rpy_mobility(space_fns,
                       a: Union[float, Sequence[float]],
                       xi: float,
                       eta: float,
                       *,
                       rcut: Optional[float] = None,
                       P: Optional[int] = None,
                       Mgrid: Optional[int] = None,
                       Mx: Optional[int] = None,
                       My: Optional[int] = None,
                       Mz: Optional[int] = None,
                       theta: Optional[float] = None,
                       real_space_first: bool = True,
                       include_brownian: bool = True,
                       preconditioner: Optional[Preconditioner] = None,
                       fractional_coordinates: bool = True,
                       dr_threshold: Optional[float] = None,
                       capacity_multiplier: float = 1.25,
                       disable_cell_list: bool = False,
                       neighbor_format=partition.NeighborListFormat.OrderedSparse,
                       extra_capacity: int = 0,
                       lattice_extent: Optional[int] = None,
                       lattice_extra: float = 0.0,
                       box_jump_threshold: Optional[float] = None,
                       real_space_mode: str = 'auto',
                       use_stresslet: bool = False,
                       constrained: bool = False,
                       solve_tol: float = 1e-3,
                       solve_maxiter: int = 50,
                       with_torque: bool = False,
                       delta_cut: Optional[float] = None,
                       species_rtol: float = SPECIES_RTOL):
  """Construct init/apply functions for the split-Ewald RPY mobility.

  Args:
    space_fns: Tuple of (displacement_fn, shift_fn) or
      (displacement_fn, shift_fn, box_fn). The box function is required for
      sheared or deformable boxes.
    a: Particle hydrodynamic radius, or a one-dimensional table of distinct
      radii for a discretely polydisperse suspension. A table costs one set of
      wave-space FFTs per entry, so the wave-space work grows roughly linearly
      in its length; its maximum sets the global neighbor-list radius. Which
      particle has which radius is supplied to ``init_fn``, either as
      per-particle ``radii`` or as integer ``species`` labels. Radii tables
      are UF-only: ``use_stresslet``, ``constrained`` and ``with_torque``
      remain monodisperse. Note that a table changes the *default* cutoff to
      gap semantics (see ``delta_cut``), so ``a=[r]`` and ``a=r`` agree only
      when a cutoff is given explicitly; pass ``rcut`` or ``delta_cut`` to
      compare the two paths.
    delta_cut: Surface-gap real-space cutoff, mutually exclusive with
      ``rcut``. The global neighbor radius becomes ``2*max(a) + delta_cut``
      and each pair is additionally filtered at ``a_i + a_j + delta_cut``.
      This is the size-ratio-aware knob and is the default for a radius
      table; ``rcut`` remains available in both modes as an absolute
      centre-to-centre cutoff with no per-pair filtering.
    species_rtol: Relative tolerance used to match per-particle ``radii``
      passed to ``init_fn`` against the declared table.
    xi: Ewald splitting parameter. Must be positive; xi * a ≈ 0.5 is a good
      starting point (Fiore 2017, Table I).
    eta: Solvent dynamic viscosity.
    rcut: Real-space cutoff distance. If None, chosen so that
      ε_r ≈ 1e-6.
    P: Quadrature support (number of grid points per particle in each
      dimension for spreading/interpolation). Defaults to 16.
    Mgrid: Uniform FFT grid size in all dimensions. Overridden by per-axis
      Mx/My/Mz if provided. The resolved FFT dimensions must be equal;
      rectangular or sheared physical boxes remain supported.
    Mx: FFT grid size along x. Overrides Mgrid for this axis.
    My: FFT grid size along y. Overrides Mgrid for this axis.
    Mz: FFT grid size along z. Overrides Mgrid for this axis.
    theta: Spectral Ewald Gaussian width parameter. If None, computed from
      P, xi, and M via ``choose_theta``.
    real_space_first: If True, evaluate real-space before wave-space and sum
      as U_r + U_w; otherwise U_w + U_r. Affects floating-point ordering
      only.
    include_brownian: If True (default), attach the wave-space square-root
      sampler so that Brownian noise can be drawn via ``apply_fn``.
    preconditioner: Preconditioner for the real-space Lanczos M_r^{1/2}
      solve. Defaults to a Jacobi (diagonal) preconditioner built from the
      RPY self-mobility.
    fractional_coordinates: If True (default), positions are interpreted as
      fractional (scaled) coordinates in [0, 1)^d.
    dr_threshold: Neighbor-list rebuild threshold. Passed to
      ``build_Mr_apply``.
    capacity_multiplier: Neighbor-list capacity safety factor. Default is 1.25,
      passed to ``build_Mr_apply``.
    disable_cell_list: If True, use brute-force neighbor search instead of
      cell lists.
    neighbor_format: Neighbor list storage format (Dense, Sparse, or
      OrderedSparse). Default is OrderedSparse.
    extra_capacity: Additional neighbor-list slots beyond the estimate. Default
      is 0, passed to ``build_Mr_apply``.
    lattice_extent: Number of periodic lattice images in each direction for
      the real-space sum. If None, determined from rcut and the box.
    lattice_extra: Extra fractional padding added to the lattice extent. 
      Default is 0.0, passed to ``build_Mr_apply``.
    box_jump_threshold: Maximum allowed fractional box change before forcing
      a neighbor-list rebuild. Default is None, passed to ``build_Mr_apply``.
    real_space_mode: Real-space kernel policy. ``'lattice'`` always uses
      lattice-image accumulation, ``'min_image'`` enforces minimum-image-only
      evaluation (requires ``rcut <= 0.5 * sigma_min(box)``), and ``'auto'``
      picks the safe option per box (default).
    use_stresslet: If True, build the grand mobility from force and
      traceless couplet inputs and return velocity plus traceless velocity
      gradient. Brownian sampling is not implemented for this mode.
    constrained: If True (requires ``use_stresslet=True``), apply the
      stresslet-constrained mobility ``R_FU^{-1} = M_UF - M_US M_ES^{-1}
      M_EF``: the rigid constraint E = 0 is enforced by solving for the
      stresslet matrix-free (GMRES on M_ES), and ``apply_fn`` returns
      ``((velocities, stresslets), next_state)``. The couplet input is gone
      from this path -- the stresslet is solved for, not supplied.
    solve_tol: Relative GMRES tolerance for the stresslet constraint solve
      (constrained mode only). Default 1e-3 (Fiore & Swan 2018); tighten
      to ~1e-6+ when separating solver error from physics error.
    solve_maxiter: GMRES Krylov basis size (static int, constrained mode
      only). M_ES is well conditioned (~8-10 iterations); approaching this
      limit signals a bug, not a tight tolerance.
    with_torque: If True (requires ``constrained=True``), ``apply_fn``
      accepts applied ``torques`` and returns
      ``((velocities, stresslets, angular_velocities), next_state)``.

  Returns:
    A tuple ``(init_fn, apply_fn)`` where:

    **init_fn(positions_frac, *, radii=None, species=None,
    wave_state=None, **kwargs) -> RpyState**
      Build the initial mobility state (neighbor list + wave-space arrays)
      for a given configuration. Keyword arguments such as ``gamma_xy`` or
      ``shear=(γ_xy, γ_xz, γ_yz)`` are forwarded to set the current box
      deformation. ``wave_state`` may be reused across configurations with
      identical box and wave-grid parameters to avoid rebuilding the same
      wave-space modes.

    **apply_fn(state, positions_frac, forces, *, couplets=None,
    brownian_key=None,
    kT=None, dt=None, mr_iters=10, **kwargs)**
      Apply the mobility operator and optionally sample Brownian noise.

      *Deterministic mode* (``brownian_key=None``):
        Returns ``(velocities, next_state)`` where
        ``velocities = M · forces`` (shape ``(N, dim)``).
        With ``use_stresslet=True``, returns
        ``((velocities, gradients), next_state)`` where ``gradients`` has
        shape ``(N, 3, 3)`` and ``couplets`` defaults to zeros.

      *Stochastic mode* (``brownian_key`` provided, requires ``kT`` and
      ``dt``):
        Returns ``(velocities, noise, next_state, info)`` where ``noise``
        is the Brownian displacement √(2 kT dt) M^{1/2} z (shape
        ``(N, dim)``) and ``info`` is a dict with keys
        ``'real_solver_rel_change'``, ``'real_solver_iters'``, and
        ``'real_solver_converged'``.

    **apply_fn.with_brownian(state, positions_frac, forces, key, *,
    kT, dt, mr_iters=10, **kwargs)**
      Convenience wrapper that always includes Brownian noise. Returns
      ``(velocities, noise, next_state, rel_change, iters, converged)``.
      
  Usage:
    ```python
    # Build the mobility operator.
    init_fn, apply_fn = build_rpy_mobility(
        space_fns=(displacement_fn, shift_fn, box_fn),
        a=0.5,
        xi=3.0,
        eta=1.0,
        rcut=1.0,
        Mgrid=32,
        theta=None,
        real_space_first=True,
        include_brownian=True,
    )

    # Initialize the state for a given configuration.
    state = init_fn(positions_frac, gamma_xy=0.1)

    # Apply the operator to get velocities and Brownian noise.
    velocities, noise, next_state, info = apply_fn.with_brownian(
        state,
        positions_frac,
        forces,
        key=jax.random.PRNGKey(0),
        kT=1.0,
        dt=0.01,
        mr_iters=10,
    )
  """

  # -- Validate inputs and unpack space functions ---------------------------
  xi = _check_xi(xi)
  eta = _check_positive(eta, 'eta')
  a, species_table, species_mode = _normalize_radius_table(a, rtol=species_rtol)
  if species_mode:
    if use_stresslet or constrained or with_torque:
      raise ValueError(
          'A radius table is supported only for the UF mobility; the '
          'stresslet, constrained and torque paths are monodisperse. Pass a '
          'scalar a.')
    species_radii_arr = jnp.asarray(species_table, dtype=REAL_DTYPE)
    n_species = int(species_table.size)
    a_max = float(np.max(species_table))
  else:
    species_radii_arr = None
    n_species = 1
    a_max = a

  # rcut is an absolute centre-to-centre cutoff; delta_cut is a surface gap.
  # Both mean the same thing for a scalar radius and for a table.
  if rcut is not None and delta_cut is not None:
    raise ValueError('Specify only one of rcut and delta_cut.')
  if delta_cut is not None:
    delta_cut = _check_positive(delta_cut, 'delta_cut')
    rcut_value = 2.0 * a_max + delta_cut
  elif rcut is not None:
    rcut_value = _resolve_rcut(xi, rcut)
    if species_mode and rcut_value <= 2.0 * a_max:
      raise ValueError(
          f'rcut={rcut_value} is not larger than the largest pair diameter '
          f'2*max(a)={2.0 * a_max}, so no pair of the largest species could '
          f'ever interact. Raise rcut, or use delta_cut to set a surface gap.')
  elif species_mode:
    # Default to gap semantics for a table: a single absolute cutoff would be
    # a different number of surface gaps for each size ratio.
    delta_cut = _resolve_rcut(xi, None)
    rcut_value = 2.0 * a_max + delta_cut
  else:
    rcut_value = _resolve_rcut(xi, None)

  if constrained and not use_stresslet:
    raise ValueError('constrained=True requires use_stresslet=True '
                     '(no dipole machinery to constrain).')
  if with_torque and not constrained:
    raise ValueError('with_torque=True requires constrained=True.')

  if len(space_fns) < 2:
    raise ValueError('space_fns must contain displacement and shift functions.')

  displacement_fn, _ = space_fns[:2]
  box_fn = space_fns[2] if len(space_fns) > 2 else None
  has_box_fn = box_fn is not None

  # -- Build real-space operator (neighbor list + pairwise RPY) -------------
  real_builder = build_Mr_grand_apply if use_stresslet else build_Mr_apply
  Mr_init, Mr_apply = real_builder(
      space_fns,
      a,
      xi,
      eta,
      rcut_value,
      fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      neighbor_format=neighbor_format,
      extra_capacity=extra_capacity,
      lattice_extent=lattice_extent,
      lattice_extra=lattice_extra,
      box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode,
      **({} if use_stresslet else {'delta_cut': delta_cut}),
  )

  # -- Resolve wave-space grid, preconditioner, and static factors ---------
  Mx_, My_, Mz_, P_ = _resolve_wave_grid(Mgrid, Mx, My, Mz, P)
  theta_ = theta
  precond = (_resolve_preconditioner(preconditioner, a=a, xi=xi, eta=eta)
             if not species_mode else preconditioner)
  # Pre-compute static quadrature weights and deconvolution filter
  # (Eq. 16/20); these are reused for every live-box wave evaluation.
  wave_static = _prepare_wave_static_factors(
      xi=xi,
      theta=theta_,
      Mx=Mx_,
      My=My_,
      Mz=Mz_,
      P_support=P_,
  )

  # -- Wave-state factory (rebuilt per box for exact deformed mobility) -----
  def _build_wave_state_for_box(
      box_matrix: jnp.ndarray,
      species=None,
      species_radii=None,
  ) -> WaveSpaceState:
    if species_mode and (species is None or species_radii is None):
      # Falling through with species=None would silently rebuild a
      # monodisperse shape factor at species_radii[0]. Fail loudly instead:
      # every polydisperse rebuild must carry the labels forward.
      raise ValueError(
          'Polydisperse wave states must be rebuilt with their species '
          'labels and radii; got species=None.')
    if use_stresslet:
      # Grand path: polydisperse radii are rejected in the builder, so
      # species is always None here.
      return build_Mw_grand_state(
          box_matrix,
          a,
          xi,
          eta,
          Mx_,
          My_,
          Mz_,
          P_,
          theta=theta_,
          fractional_coordinates=True,
          attach_sqrt=constrained and include_brownian,
      )
    return build_Mw_state(
        box_matrix,
        a,
        xi,
        eta,
        Mx_,
        My_,
        Mz_,
        P_,
        theta=theta_,
        fractional_coordinates=True,
        attach_sqrt=include_brownian,
        attach_fused=include_brownian,
        species=species,
        species_radii=species_radii,
    )

  # -- init_fn: allocate neighbor list and wave-space arrays ---------------
  def init_fn(positions_frac, *, radii=None, species=None,
              wave_state: Optional[WaveSpaceState] = None, **kwargs):
    positions_frac = jnp.asarray(positions_frac)
    n_particles = int(positions_frac.shape[0])
    if species_mode:
      if radii is not None and species is not None:
        raise ValueError('Specify only one of radii and species.')
      if radii is not None:
        species_np = _species_from_declared_table(
            radii, species_table, n_particles, rtol=species_rtol)
      elif species is not None:
        species_np = _validate_species_labels(species, n_particles, n_species)
      elif n_species == 1:
        species_np = np.zeros((n_particles,), dtype=np.int32)
      else:
        raise ValueError(
            'A polydisperse init_fn needs to know which particle has which '
            'radius: pass per-particle radii as radii=..., or integer labels '
            'into the radius table as species=... .')
      _warn_unused_species(species_np, n_species)
      species_arr = jnp.asarray(species_np, dtype=jnp.int32)
      radii_arr = species_radii_arr[species_arr]
      species_radii_state = species_radii_arr
    else:
      if radii is not None or species is not None:
        raise ValueError(
            'radii/species need a polydisperse radius table; build the '
            'mobility with a=[r0, r1, ...] instead of a scalar a.')
      radii_arr = jnp.full((n_particles,), a, dtype=REAL_DTYPE)
      species_arr = None
      species_radii_state = None
    dim = int(positions_frac.shape[1])
    combined_kwargs = _normalize_runtime_shear_kwargs(kwargs, dim)
    active_box = current_box_matrix(displacement_fn, box_fn, dim, **combined_kwargs)

    L_min = float(jnp.min(jnp.linalg.norm(active_box, axis=0)))
    if rcut_value > 0.5 * L_min:
      warnings.warn(
          (
              f"Real-space cutoff rcut={rcut_value:.2f} exceeds half the minimum box "
              f"dimension ({0.5 * L_min:.2f}). Consider increasing xi={xi:.2f} "
              "and compensating with a finer wave-space grid."
          ),
          UserWarning,
          stacklevel=2,
      )

    if use_stresslet:
      real_state = Mr_init(positions_frac, **combined_kwargs)
    else:
      real_state = Mr_init(positions_frac, radii=radii_arr, **combined_kwargs)

    if wave_state is None:
      wave_state = _build_wave_state_for_box(
          active_box, species=species_arr, species_radii=species_radii_state)
    elif species_mode:
      wave_state = WaveSpaceState(
          params=wave_state.params,
          modes=wave_state.modes,
          species=species_arr,
          species_radii=species_radii_state,
          apply_fn=wave_state.apply_fn,
          sqrt_fn=wave_state.sqrt_fn,
          fused_fn=wave_state.fused_fn,
      )

    state_precond = precond

    return RpyState(
        real=real_state,
        wave=wave_state,
        preconditioner=state_precond,
    )

  def _resolve_current_box(dim: int, combined_kwargs) -> Optional[jnp.ndarray]:
    if has_box_fn:
      return current_box_matrix(displacement_fn, box_fn, dim, **combined_kwargs)
    return None

  def _finalize_step(
      *,
      Ur: jnp.ndarray,
      Uw: jnp.ndarray,
      real_state: RealSpaceState,
      wave_state: WaveSpaceState,
      state_preconditioner: Optional[Preconditioner],
  ) -> Tuple[jnp.ndarray, RpyState]:
    velocities = Ur + Uw if real_space_first else Uw + Ur
    next_state = _compose_next_state(
        real_state=real_state,
        wave_state=wave_state,
        preconditioner=state_preconditioner,
    )
    return velocities, next_state

  def _finalize_grand_step(
      *,
      Ur: jnp.ndarray,
      Dr: jnp.ndarray,
      Uw: jnp.ndarray,
      Dw: jnp.ndarray,
      real_state: RealSpaceState,
      wave_state: WaveSpaceState,
      state_preconditioner: Optional[Preconditioner],
  ) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], RpyState]:
    if real_space_first:
      velocities = Ur + Uw
      gradients = Dr + Dw
    else:
      velocities = Uw + Ur
      gradients = Dw + Dr
    next_state = _compose_next_state(
        real_state=real_state,
        wave_state=wave_state,
        preconditioner=state_preconditioner,
    )
    return (velocities, traceless(gradients)), next_state

  def _apply_wave_components(
      *,
      wave_state: WaveSpaceState,
      positions_frac: jnp.ndarray,
      forces: jnp.ndarray,
      current_box: Optional[jnp.ndarray],
      key_wave: Optional[jax.Array] = None,
  ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray], WaveSpaceState]:
    # Exact live-box path: one call yields deterministic wave velocity and
    # optional stochastic wave sample.
    if current_box is not None:
      Uw, wave_noise = _apply_wave_exact(
          static=wave_static,
          current_box=current_box,
          positions_frac=positions_frac,
          forces=forces,
          a=a,
          xi=xi,
          eta=eta,
          species=wave_state.species,
          species_radii=wave_state.species_radii,
          key_wave=key_wave,
      )
      if not isinstance(current_box, jax_core.Tracer):
        wave_state = _build_wave_state_for_box(
            current_box, species=wave_state.species,
            species_radii=wave_state.species_radii)
      return Uw, wave_noise, wave_state

    # Static-box deterministic-only path.
    if key_wave is None:
      if wave_state.apply_fn is None:
        raise ValueError('wave-space operator missing from state; run init_fn first.')
      return wave_state.apply_fn(
          positions_frac, forces, species=wave_state.species,
          species_radii=wave_state.species_radii), None, wave_state

    # Static-box stochastic path: prefer fused deterministic+stochastic wave call.
    if wave_state.fused_fn is not None:
      Uw, wave_noise = wave_state.fused_fn(
          key_wave,
          positions_frac,
          forces,
          species=wave_state.species,
          species_radii=wave_state.species_radii,
      )
      return Uw, wave_noise, wave_state

    # Defensive fallback when fused_fn is unavailable.
    if wave_state.apply_fn is None:
      raise ValueError('wave-space operator missing from state; run init_fn first.')
    if wave_state.sqrt_fn is None:
      raise ValueError('wave-space sampler missing from state; run init_fn first.')
    Uw = wave_state.apply_fn(
        positions_frac, forces, species=wave_state.species,
        species_radii=wave_state.species_radii)
    wave_noise = wave_state.sqrt_fn(
        key_wave, positions_frac, species=wave_state.species,
        species_radii=wave_state.species_radii)
    return Uw, wave_noise, wave_state

  def _apply_wave_components_grand(
      *,
      wave_state: WaveSpaceState,
      positions_frac: jnp.ndarray,
      forces: jnp.ndarray,
      couplets: jnp.ndarray,
      current_box: Optional[jnp.ndarray],
  ) -> Tuple[jnp.ndarray, jnp.ndarray, WaveSpaceState]:
    if current_box is not None:
      Uw, Dw = _apply_wave_exact_grand(
          static=wave_static,
          current_box=current_box,
          positions_frac=positions_frac,
          forces=forces,
          couplets=couplets,
          a=a,
          xi=xi,
          eta=eta,
      )
      if not isinstance(current_box, jax_core.Tracer):
        wave_state = _build_wave_state_for_box(current_box)
      return Uw, Dw, wave_state

    if wave_state.apply_fn is None:
      raise ValueError('grand wave-space operator missing from state; run init_fn first.')
    Uw, Dw = wave_state.apply_fn(positions_frac, forces, couplets)
    return Uw, Dw, wave_state

  # -- apply_fn: deterministic + optional Brownian in one call -------------
  def apply_fn(state: RpyState,
               positions_frac,
               forces,
               *,
               couplets: Optional[jnp.ndarray] = None,
               torques: Optional[jnp.ndarray] = None,
               stresslet_guess: Optional[jnp.ndarray] = None,
               brownian_key: Optional[jax.Array] = None,
               kT: Optional[float] = None,
               dt: Optional[float] = None,
               mr_iters: int = 10,
               **kwargs):
    positions_frac = jnp.asarray(positions_frac)
    forces = jnp.asarray(forces)

    dim = int(positions_frac.shape[1])
    combined_kwargs = _normalize_runtime_shear_kwargs(kwargs, dim)
    current_box = _resolve_current_box(dim, combined_kwargs)

    if not constrained:
      if torques is not None:
        raise ValueError('torques are only accepted in constrained mode '
                         '(build_rpy_mobility(..., constrained=True, '
                         'with_torque=True)).')
      if stresslet_guess is not None:
        raise ValueError('stresslet_guess is only accepted in constrained mode.')

    if constrained:
      if brownian_key is not None:
        raise ValueError(
            'A single constrained mobility application with Brownian slip '
            'has no meaning outside a time step. Use '
            'apply_fn.make_brownian_step(...) to build the constrained '
            'Brownian midpoint stepper.')
      if couplets is not None:
        raise ValueError('couplets may not be passed in constrained mode; '
                         'the stresslet is solved for, not supplied.')
      if torques is not None and not with_torque:
        raise ValueError('torques require build_rpy_mobility(..., '
                         'with_torque=True).')

      forces = jnp.asarray(forces, dtype=REAL_DTYPE)
      if with_torque and torques is not None:
        torques_local = jnp.asarray(torques, dtype=REAL_DTYPE)
        C_applied = torque_to_couplet(torques_local)
      else:
        torques_local = None
        C_applied = jnp.zeros(
            positions_frac.shape[:-1] + (3, 3), dtype=REAL_DTYPE)

      # RHS grand call fused with the state refresh: one Mr_apply rebuilds
      # the neighbor list, one wave call refreshes/rebuilds the wave state.
      (Ur, Dr), real_state = Mr_apply(
          state.real, positions_frac, forces, C_applied, **combined_kwargs)
      Uw, Dw, wave_state = _apply_wave_components_grand(
          wave_state=state.wave,
          positions_frac=positions_frac,
          forces=forces,
          couplets=C_applied,
          current_box=current_box,
      )
      if real_space_first:
        U_applied, D_applied = Ur + Uw, traceless(Dr + Dw)
      else:
        U_applied, D_applied = Uw + Ur, traceless(Dw + Dr)

      # Fixed-state grand matvec over the refreshed states; covers both the
      # static-box and live-box/shear paths.
      def grand_mv(F, C):
        Ur_, Dr_ = mr_grand_matvec(real_state, positions_frac, F, C)
        if current_box is not None:
          Uw_, Dw_ = _apply_wave_exact_grand(
              static=wave_static,
              current_box=current_box,
              positions_frac=positions_frac,
              forces=F,
              couplets=C,
              a=a,
              xi=xi,
              eta=eta,
          )
        else:
          Uw_, Dw_ = wave_state.apply_fn(positions_frac, F, C)
        if real_space_first:
          return Ur_ + Uw_, traceless(Dr_ + Dw_)
        return Uw_ + Ur_, traceless(Dw_ + Dr_)

      if stresslet_guess is None:
        guess5 = jnp.zeros(positions_frac.shape[:-1] + (5,), dtype=REAL_DTYPE)
      else:
        stresslet_guess = jnp.asarray(stresslet_guess, dtype=REAL_DTYPE)
        if stresslet_guess.shape[-1] == 5:
          guess5 = stresslet_guess
        else:
          guess5 = couplet_to_stresslet_torque(stresslet_guess)[0]

      solve_fn = make_constrained_solver(
          grand_mv,
          with_torque=with_torque,
          solve_tol=solve_tol,
          solve_maxiter=solve_maxiter,
      )
      U, S5, Omega, _ = solve_fn(
          forces,
          torques=torques_local,
          stresslet_guess=guess5,
          applied_output=(U_applied, D_applied),
      )
      stresslets = stresslet_to_couplet(S5)
      next_state = _compose_next_state(
          real_state=real_state,
          wave_state=wave_state,
          preconditioner=state.preconditioner,
      )
      if with_torque:
        return (U, stresslets, Omega), next_state
      return (U, stresslets), next_state

    if use_stresslet:
      if brownian_key is not None:
        raise NotImplementedError(
            'Brownian sampling for stresslet/couplet moments is not implemented.')
      if couplets is None:
        couplets_local = jnp.zeros(positions_frac.shape[:-1] + (3, 3), dtype=REAL_DTYPE)
      else:
        couplets_local = traceless(jnp.asarray(couplets, dtype=REAL_DTYPE))
      (Ur, Dr), real_state = Mr_apply(
          state.real, positions_frac, forces, couplets_local, **combined_kwargs)
      Uw, Dw, wave_state = _apply_wave_components_grand(
          wave_state=state.wave,
          positions_frac=positions_frac,
          forces=forces,
          couplets=couplets_local,
          current_box=current_box,
      )
      return _finalize_grand_step(
          Ur=Ur,
          Dr=Dr,
          Uw=Uw,
          Dw=Dw,
          real_state=real_state,
          wave_state=wave_state,
          state_preconditioner=state.preconditioner,
      )

    if couplets is not None:
      raise ValueError("couplets may only be passed when build_rpy_mobility(..., use_stresslet=True).")

    Ur, real_state = Mr_apply(state.real, positions_frac, forces, **combined_kwargs)

    if brownian_key is None:
      Uw, _, wave_state = _apply_wave_components(
          wave_state=state.wave,
          positions_frac=positions_frac,
          forces=forces,
          current_box=current_box,
      )
      velocities, next_state = _finalize_step(
          Ur=Ur,
          Uw=Uw,
          real_state=real_state,
          wave_state=wave_state,
          state_preconditioner=state.preconditioner,
      )
      return velocities, next_state

    if not include_brownian:
      raise ValueError('Brownian sampling was disabled; rebuild with include_brownian=True.')
    if kT is None or dt is None:
      raise ValueError('kT and dt are required when requesting Brownian noise.')

    key_real, key_wave = jax.random.split(brownian_key)
    real_noise, rel_change, iters_used, converged = _sample_real_space_noise(
        key_real=key_real,
        real_state=real_state,
        positions_frac=positions_frac,
        state_preconditioner=state.preconditioner,
        mr_iters=mr_iters,
    )
    Uw, wave_noise, wave_state = _apply_wave_components(
        wave_state=state.wave,
        positions_frac=positions_frac,
        forces=forces,
        current_box=current_box,
        key_wave=key_wave,
    )
    if wave_noise is None:
      raise ValueError('Wave-space stochastic sampler returned None in Brownian mode.')

    velocities, next_state = _finalize_step(
        Ur=Ur,
        Uw=Uw,
        real_state=real_state,
        wave_state=wave_state,
        state_preconditioner=state.preconditioner,
    )
    noise = _combine_brownian_noise(
        real_noise=real_noise,
        wave_noise=wave_noise,
        kT=kT,
        dt=dt,
    )
    info = {
        'real_solver_rel_change': rel_change,
        'real_solver_iters': iters_used,
        'real_solver_converged': converged,
    }
    return velocities, noise, next_state, info

  # -- Convenience wrapper: always returns Brownian components --------------
  def apply_with_brownian(state: RpyState,
                          positions_frac,
                          forces,
                          key: jax.Array,
                          *,
                          kT: float,
                          dt: float,
                          mr_iters: int = 10,
                          **kwargs):
    velocities, noise, next_state, info = apply_fn(
        state,
        positions_frac,
        forces,
        brownian_key=key,
        kT=kT,
        dt=dt,
        mr_iters=mr_iters,
        **kwargs,
    )
    return (
        velocities,
        noise,
        next_state,
        info['real_solver_rel_change'],
        info['real_solver_iters'],
        info['real_solver_converged'],
    )

  apply_fn.with_brownian = apply_with_brownian
  # Expose the resolved wave-space static factors and box helpers so downstream
  # builders (the Fast Stokesian Dynamics saddle/Brownian path) can reuse the
  # *exact* deformed-box grand wave operator/noise (`_apply_wave_exact_grand`,
  # `_sample_wave_grand_noise`) rather than the static cached modes -- a single
  # source of truth for the live-box wave physics under shear.
  apply_fn.wave_static = wave_static
  apply_fn.resolve_current_box = _resolve_current_box
  apply_fn.has_box_fn = has_box_fn

  # -- Constrained Brownian midpoint stepper --------------------------------
  if constrained and include_brownian:
    shift_fn = space_fns[1]

    def _mobility_init_for_step(positions_frac, *,
                                extra_capacity_override=None,
                                wave_state: Optional[WaveSpaceState] = None,
                                **kwargs):
      """Allocate an `RpyState` for the constrained stepper at the live box.

      Passed to `make_constrained_brownian_step` as `mobility_init_fn`; rebuilds
      the real-space neighbor list (honoring `extra_capacity_override` for
      overflow replay) and the wave state for the box implied by the shear
      kwargs, reusing a supplied `wave_state` when one is threaded in.
      """
      positions_frac = jnp.asarray(positions_frac)
      dim = int(positions_frac.shape[1])
      combined_kwargs = _normalize_runtime_shear_kwargs(kwargs, dim)
      active_box = current_box_matrix(
          displacement_fn, box_fn, dim, **combined_kwargs)
      real_state = Mr_init(
          positions_frac, extra_capacity_override=extra_capacity_override,
          **combined_kwargs)
      if wave_state is None:
        wave_state = _build_wave_state_for_box(active_box)
      return RpyState(
          real=real_state,
          wave=wave_state,
          preconditioner=precond,
      )

    def _wave_apply_grand_for_step(wave_state, positions_frac, forces,
                                   couplets, current_box):
      """Grand wave-space apply (returns refreshed state) for the RHS build."""
      return _apply_wave_components_grand(
          wave_state=wave_state,
          positions_frac=positions_frac,
          forces=forces,
          couplets=couplets,
          current_box=current_box,
      )

    def _wave_matvec_for_step(wave_state, positions_frac, forces, couplets,
                              current_box):
      """Fixed-state grand wave matvec for the GMRES M_ES operator.

      Uses the exact deformed-box path when a `current_box` is supplied (safe
      inside scan/fori_loop), else the precomputed cached modes.
      """
      if current_box is not None:
        return _apply_wave_exact_grand(
            static=wave_static,
            current_box=current_box,
            positions_frac=positions_frac,
            forces=forces,
            couplets=couplets,
            a=a,
            xi=xi,
            eta=eta,
        )
      return wave_state.apply_fn(positions_frac, forces, couplets)

    def _wave_noise_for_step(wave_state, positions_frac, key, current_box):
      """Draw the wave-space grand Brownian slip (analytic Fourier sqrt).

      Deformed-box path when sheared; otherwise the precomputed `sqrt_fn`
      attached to the wave state by `build_grand_wave_modes(attach_sqrt=True)`.
      """
      if current_box is not None:
        return _sample_wave_grand_noise(
            static=wave_static,
            current_box=current_box,
            positions_frac=positions_frac,
            key_wave=key,
            a=a,
            xi=xi,
            eta=eta,
        )
      if wave_state.sqrt_fn is None:
        raise ValueError('grand wave-space sampler missing from state; '
                         'run init_fn (or brownian_init_fn) first.')
      return wave_state.sqrt_fn(key, positions_frac)

    def make_brownian_step(force_fn=None, *, kT, dt, integrator='midpoint',
                           torque_fn=None, mr_iters=50, lanczos_tol=1e-3,
                           return_residual=False):
      """Build (brownian_init_fn, step_fn) for constrained Brownian dynamics.

      ``force_fn(positions_frac, **step_kwargs) -> (N, 3)`` supplies the
      conservative forces (evaluated at the start-of-step configuration);
      None means free diffusion.  ``torque_fn`` requires the builder flag
      ``with_torque=True``.  See
      ``rpy_brownian_constrained.make_constrained_brownian_step``.
      """
      if torque_fn is not None and not with_torque:
        raise ValueError('torque_fn requires build_rpy_mobility(..., '
                         'with_torque=True).')
      return make_constrained_brownian_step(
          mobility_init_fn=_mobility_init_for_step,
          mr_apply=Mr_apply,
          wave_apply_grand=_wave_apply_grand_for_step,
          wave_matvec=_wave_matvec_for_step,
          wave_noise=_wave_noise_for_step,
          normalize_kwargs=_normalize_runtime_shear_kwargs,
          resolve_current_box=_resolve_current_box,
          grand_precond=grand_jacobi_preconditioner(a, xi, eta),
          real_space_first=real_space_first,
          shift_fn=shift_fn,
          force_fn=force_fn,
          kT=kT,
          dt=dt,
          integrator=integrator,
          torque_fn=torque_fn,
          with_torque=with_torque,
          mr_iters=mr_iters,
          lanczos_tol=lanczos_tol,
          solve_tol=solve_tol,
          solve_maxiter=solve_maxiter,
          return_residual=return_residual,
      )

    apply_fn.make_brownian_step = make_brownian_step

  return init_fn, apply_fn


# -----------------------------------------------------------------------------
# Public Brownian increment utility
# -----------------------------------------------------------------------------
def brownian_increment(key: jax.Array,
                       state: RpyState,
                       positions_frac: jnp.ndarray,
                       *,
                       kT: float,
                       dt: float,
                       mr_iters: int = 10) -> jnp.ndarray:
  """Draw the total Brownian increment dB for the provided state and box.

  The wave-space sampler is attached to `state.wave`, which must correspond to
  the box encoded in `state.real`.
  """
  positions_frac = jnp.asarray(positions_frac)
  key_real, key_wave = jax.random.split(key)
  real_sample_real, _, _, _ = _sample_real_space_noise(
      key_real=key_real,
      real_state=state.real,
      positions_frac=positions_frac,
      state_preconditioner=state.preconditioner,
      mr_iters=mr_iters,
  )
  if state.wave.sqrt_fn is None:
    raise ValueError('wave-space sampler missing; rebuild with include_brownian=True.')
  wave_sample_real = state.wave.sqrt_fn(
      key_wave, positions_frac, species=state.wave.species,
      species_radii=state.wave.species_radii)
  return _combine_brownian_noise(
      real_noise=real_sample_real,
      wave_noise=wave_sample_real,
      kT=kT,
      dt=dt,
  )
