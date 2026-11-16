"""Near-field lubrication resistance table: loading and interpolation.

Loads the committed ``data/resistance_table.npz``, regenerated from the
Townsend and Wilson expressions by ``data/generate_resistance_table.py``,
and provides a pure-JAX, vmappable scalar lookup using FSD's interpolation
scheme of the original FSD code.

The 22 monodisperse scalar functions are *already* the near-field part (exact
Jeffrey-Onishi minus the two-body far-field multipole), tabulated against the
center-to-center distance ``s = r/a`` and indexed in log-space of the surface
gap ``xi = s - 2``.

Column order (see :data:`COLUMN_NAMES`)::

    [ XA11, XA12, YA11, YA12, YB11, YB12, XC11, XC12, YC11, YC12,
      XG11, XG12, YG11, YG12, YH11, YH12,
      XM11, XM12, YM11, YM12, ZM11, ZM12 ]

Interpolation contract (must match FSD bit-for-bit; the transcription test
cannot catch an error here, so it is pinned to the source):

  * ``xi = max(r / a - 2, min_gap)`` and ``s = 2 + xi``: a pair closer than
    the clamp is evaluated at the clamp gap.
  * Lower row index in log-space, floored using the table's ``xi_min`` and
    ``dr`` metadata:
    ``ind = floor(log10(xi / xi_min) / dr)``  (C++ truncates the float cast;
    ``floor`` matches for the positive argument), then clipped to
    ``[0, N_DIST - 2]`` so ``ind`` and ``ind + 1`` are valid.
  * Lerp weight in *raw distance* using the stored tabulated distances:
    ``fac = (s - dist[ind]) / (dist[ind + 1] - dist[ind])``, clipped to [0, 1].
  * Result: ``vals[ind] + fac * (vals[ind + 1] - vals[ind])``.

``min_gap`` (a surface gap in units of ``a``, default
:data:`DEFAULT_MIN_GAP` ``= 1e-3``) is the lubrication clamp: pairs closer
than it take the resistance evaluated at exactly that gap, so the resistance
is constant below it. It is an argument of the builders
(``build_nearfield_resistance``, ``build_saddle_solve``,
``build_sd_brownian_step`` and the ``simulate.sd`` integrators), not global
state. It changes the physical resistance and its Brownian covariance
together. It caps the near-contact stiffness (``XA11 ~ 1/(4 xi)``), which
bounds the saddle conditioning -- and therefore GMRES iteration counts -- on
contact-rich configurations. ``min_gap=0`` uses the whole table in float64;
in float32 the clamp is never below ``1e-5``, because smaller
center-to-center increments are poorly resolved at ``s ~= 2``. Approaching
``s = 4``, the weight ``fac -> 1`` lerps toward the all-zero final row.

The clamp is not only a conditioning knob: it also sets a **ceiling on the
Brownian RFD step** ``rfd_epsilon``. Flattening the resistance leaves a corner
where the plateau meets the diverging near-contact branch, and a centred finite
difference that straddles that corner converges to the average of the two
one-sided slopes rather than to either one, biasing the thermal drift for
near-contact pairs. ``sd_brownian.rfd_epsilon_bounds`` derives the resulting
window and ``build_sd_brownian_step`` enforces it; see "The RFD step and the
lubrication clamp are coupled" in ``STOKESIAN_DYNAMICS.md``. Raising this gap
widens that window as well as easing conditioning, which is why it -- rather
than the RFD step -- is the knob to turn when no valid step exists.

The lubrication cutoff itself (``r < r_lub = 4a``) is enforced by the caller's
neighbor mask, never by this table.

The 2000 rows span gaps ``1e-8..2``. Townsend's (2023) corrected
Jeffrey-Onishi expressions cover gaps through ``0.01``, a slope-limited bridge
joins Wilson's (2013) Lamb/reflection solution at ``0.02``, and the two-body FTS
far-field resistance is subtracted throughout.

With ``min_gap=0`` in float64 the near-contact resistance is up to ``1e4``x
stiffer than the legacy table for overlapping / deeply contacting pairs
(XA11 ~ 1/(4 xi)), which increases saddle GMRES iteration counts on
contact-rich configurations.
"""

import os
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from jax_md.hydro.rpy_real_det_helpers import REAL_DTYPE


COLUMN_NAMES = (
    'XA11', 'XA12', 'YA11', 'YA12', 'YB11', 'YB12', 'XC11', 'XC12', 'YC11',
    'YC12', 'XG11', 'XG12', 'YG11', 'YG12', 'YH11', 'YH12', 'XM11', 'XM12',
    'YM11', 'YM12', 'ZM11', 'ZM12',
)
COLUMN_INDEX = {name: i for i, name in enumerate(COLUMN_NAMES)}

R_LUB_OVER_A = 4.0        # lubrication cutoff in units of the radius a

_TABLE_PATH = os.path.join(
    os.path.dirname(__file__), 'data', 'resistance_table.npz')
DEFAULT_MIN_GAP = 1e-3    # default lubrication clamp gap in units of a
_FLOAT32_MIN_GAP = 1e-5   # smallest gap the table resolves in float32


def resolve_min_gap(min_gap=None) -> float:
  """Lubrication clamp gap (units of ``a``) used for a requested ``min_gap``.

  ``None`` selects :data:`DEFAULT_MIN_GAP`. In float32 the result is never
  below ``1e-5``; in float64 ``0`` uses the whole table. Non-finite or
  negative gaps, and gaps at or beyond the lubrication cutoff, are rejected.
  """
  gap = DEFAULT_MIN_GAP if min_gap is None else float(min_gap)
  if not np.isfinite(gap) or gap < 0.0:
    raise ValueError(
        'min_gap must be a finite, non-negative surface gap in units of a, '
        'got %r' % (min_gap,))
  if gap >= R_LUB_OVER_A - 2.0:
    raise ValueError(
        'min_gap=%r reaches the lubrication cutoff (gap %r)'
        % (min_gap, R_LUB_OVER_A - 2.0))
  if np.dtype(REAL_DTYPE) == np.dtype(np.float32):
    gap = max(gap, _FLOAT32_MIN_GAP)
  return gap


class ResistanceTable(NamedTuple):
  """Immutable container for the loaded table arrays."""
  dist: jnp.ndarray   # (N_DIST,)  tabulated center-to-center distances s = r/a
  vals: jnp.ndarray   # (N_DIST, 22) near-field scalar functions
  xi_min: jnp.ndarray  # scalar, smallest tabulated surface gap (s - 2)
  dr: jnp.ndarray     # scalar, log-space discretization step


_CACHE = None


def load_resistance_table() -> ResistanceTable:
  """Load and cache the regenerated resistance table as ``REAL_DTYPE`` arrays."""
  global _CACHE
  if _CACHE is None:
    if not os.path.exists(_TABLE_PATH):
      raise FileNotFoundError(
          '%s not found; run generate_resistance_table.py in '
          'jax_md/hydro/data/.' % _TABLE_PATH)
    with np.load(_TABLE_PATH, allow_pickle=True) as npz:
      dist = jnp.asarray(npz['dist'], dtype=REAL_DTYPE)
      vals = jnp.asarray(npz['vals'], dtype=REAL_DTYPE)
      xi_min = jnp.asarray(npz['xi_min'], dtype=REAL_DTYPE)
      dr = jnp.asarray(npz['dr'], dtype=REAL_DTYPE)
      # Sanity: column ordering in the file matches our expectation.
      file_cols = tuple(str(c) for c in npz['column_names'])
    if file_cols != COLUMN_NAMES:
      raise ValueError('Table column order mismatch: %s' % (file_cols,))
    _CACHE = ResistanceTable(
        dist=dist, vals=vals, xi_min=xi_min, dr=dr)
  return _CACHE


def interpolate_scalars(r: jnp.ndarray, a, table: ResistanceTable = None, *,
                        min_gap=None):
  """Interpolate the 22 near-field scalar functions at separation(s) ``r``.

  Args:
    r: center-to-center distance(s), arbitrary leading shape ``(...)``.
    a: sphere radius (scalar).
    table: optional preloaded :class:`ResistanceTable`; loaded if omitted.
    min_gap: lubrication clamp gap in units of ``a`` (a Python float, default
      :data:`DEFAULT_MIN_GAP`); see :func:`resolve_min_gap`. Separations
      closer than it return the scalars at exactly that gap.

  Returns:
    Array of shape ``(..., 22)`` with the interpolated scalars (in FSD's
    dimensionless ``a = eta = 1`` convention; dimensional prefactors are applied
    later at tensor assembly).
  """
  gap = resolve_min_gap(min_gap)
  if table is None:
    table = load_resistance_table()
  dist = table.dist
  vals = table.vals
  xi_min = table.xi_min
  dr = table.dr
  n_dist = dist.shape[0]

  r = jnp.asarray(r, dtype=REAL_DTYPE)
  a = jnp.asarray(a, dtype=REAL_DTYPE)
  two = jnp.asarray(2.0, dtype=REAL_DTYPE)
  xi = jnp.maximum(r / a - two, jnp.asarray(gap, dtype=REAL_DTYPE))
  s = two + xi

  # Lower row index in log-space, floored (matches the C++ int cast for xi > 0).
  # Guard the log against a zero gap (``min_gap=0`` with touching or
  # overlapping spheres): it clips to the first row.
  xi_safe = jnp.maximum(xi, xi_min)
  ind_f = jnp.floor(jnp.log10(xi_safe / xi_min) / dr)
  ind = jnp.clip(ind_f.astype(jnp.int32), 0, n_dist - 2)

  d_lo = dist[ind]
  d_hi = dist[ind + 1]
  delta = d_hi - d_lo
  # Adjacent production-grid distances can coincide after float32 rounding.
  safe_delta = jnp.where(delta > 0, delta, jnp.ones_like(delta))
  fac = (s - d_lo) / safe_delta
  fac = jnp.where(delta > 0, fac, jnp.zeros_like(fac))
  fac = jnp.clip(fac, 0.0, 1.0)

  v_lo = vals[ind]                       # (..., 22)
  v_hi = vals[ind + 1]                   # (..., 22)
  return v_lo + fac[..., None] * (v_hi - v_lo)
