# Copyright 2019 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spaces in which particles are simulated.

Spaces are pairs of functions containing:
  `displacement_fn(Ra, Rb, **kwargs)`:
    Computes displacements between pairs of particles. `Ra` and `Rb` should
    be ndarrays of shape `[spatial_dim]`. Returns an ndarray of shape `[spatial_dim]`.
    To compute the displacement over more than one particle at a time see the
    :meth:`map_product`, :meth:`map_bond`, and :meth:`map_neighbor` functions.
  `shift_fn(R, dR, **kwargs)`:
    Moves points at position `R` by an amount `dR`.

Spaces can accept keyword arguments allowing the space to be changed over the
course of a simulation. For an example of this use see :meth:`periodic_general`.

Although displacement functions are compute the displacement between two
points, it is often useful to compute displacements between multiple particles
in a vectorized fashion. To do this we provide three functions: `map_product`,
`map_bond`, and `map_neighbor`:
  map_product:
    Computes displacements between all pairs of points such that if
    `Ra` has shape `[n, spatial_dim]` and `Rb` has shape `[m, spatial_dim]` then the
    output has shape `[n, m, spatial_dim]`.
  map_bond:
    Computes displacements between all points in a list such that if
    `Ra` has shape `[n, spatial_dim]` and `Rb` has shape `[m, spatial_dim]` then the
    output has shape `[n, spatial_dim]`.
  map_neighbor:
    Computes displacements between points and all of their
    neighbors such that if `Ra` has shape `[n, spatial_dim]` and `Rb` has shape
    `[n, neighbors, spatial_dim]` then the output has shape
    `[n, neighbors, spatial_dim]`.
"""

import dataclasses as _dataclasses
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Union, Tuple, Any, Optional, Dict

import numpy as onp

from jax.core import ShapedArray

from jax import eval_shape
from jax import vmap
from jax import custom_jvp

import jax
from jax import lax

import jax.numpy as jnp

from jax_md.util import Array
from jax_md.util import f32
from jax_md.util import f64
from jax_md.util import safe_mask


# Types


DisplacementFn = Callable[[Array, Array], Array]
MetricFn = Callable[[Array, Array], float]
DisplacementOrMetricFn = Union[DisplacementFn, MetricFn]

ShiftFn = Callable[[Array, Array], Array]

Space = Tuple[DisplacementFn, ShiftFn]
Box = Array


# Exceptions


class UnexpectedBoxException(Exception):
  pass


# Primitive Spatial Transforms


def inverse(box: Box) -> Box:
  """Compute the inverse of an affine transformation."""
  if jnp.isscalar(box) or box.size == 1:
    return 1 / box
  elif box.ndim == 1:
    return 1 / box
  elif box.ndim == 2:
    return jnp.linalg.inv(box)
  raise ValueError(('Box must be either: a scalar, a vector, or a matrix. '
                    f'Found {box}.'))


def _get_free_indices(n: int) -> str:
  return ''.join([chr(ord('a') + i) for i in range(n)])


def raw_transform(box: Box, R: Array) -> Array:
  """Apply an affine transformation to positions.

  See `periodic_general` for a description of the semantics of `box`.

  Args:
    box: An affine transformation described in `periodic_general`.
    R: Array of positions. Should have  shape `(..., spatial_dimension)`.

  Returns:
    A transformed array positions of shape `(..., spatial_dimension)`.
  """
  if jnp.isscalar(box) or box.size == 1:
    return R * box
  elif box.ndim == 1:
    indices = _get_free_indices(R.ndim - 1) + 'i'
    return jnp.einsum(f'i,{indices}->{indices}', box, R)
  elif box.ndim == 2:
    free_indices = _get_free_indices(R.ndim - 1)
    left_indices = free_indices + 'j'
    right_indices = free_indices + 'i'
    return jnp.einsum(f'ij,{left_indices}->{right_indices}', box, R)
  raise ValueError(('Box must be either: a scalar, a vector, or a matrix. '
                    f'Found {box}.'))


@custom_jvp
def transform(box: Box, R: Array) -> Array:
  """Apply an affine transformation to positions.

  See `periodic_general` for a description of the semantics of `box`.

  Args:
    box: An affine transformation described in `periodic_general`.
    R: Array of positions. Should have  shape `(..., spatial_dimension)`.

  Returns:
    A transformed array positions of shape `(..., spatial_dimension)`.
  """
  return raw_transform(box, R)


@transform.defjvp
def transform_jvp(primals, tangents):
  box, R = primals
  dbox, dR = tangents
  return (transform(box, R), dR + transform(dbox, R))


def pairwise_displacement(Ra: Array, Rb: Array) -> Array:
  """Compute a matrix of pairwise displacements given two sets of positions.

  Args:
    Ra: Vector of positions; `ndarray(shape=[spatial_dim])`.
    Rb: Vector of positions; `ndarray(shape=[spatial_dim])`.

  Returns:
    Matrix of displacements; `ndarray(shape=[spatial_dim])`.
  """
  if len(Ra.shape) != 1:
    msg = (
      'Can only compute displacements between vectors. To compute '
      'displacements between sets of vectors use vmap or TODO.'
    )
    raise ValueError(msg)

  if Ra.shape != Rb.shape:
    msg = 'Can only compute displacement between vectors of equal dimension.'
    raise ValueError(msg)

  return Ra - Rb


def periodic_displacement(side: Box, dR: Array) -> Array:
  """Wraps displacement vectors into a hypercube.

  Args:
    side: Specification of hypercube size. Either,
      (a) float if all sides have equal length.
      (b) ndarray(spatial_dim) if sides have different lengths.
    dR: Matrix of displacements; `ndarray(shape=[..., spatial_dim])`.
  Returns:
    Matrix of wrapped displacements; `ndarray(shape=[..., spatial_dim])`.
  """
  return jnp.mod(dR + side * f32(0.5), side) - f32(0.5) * side


def square_distance(dR: Array) -> Array:
  """Computes square distances.

  Args:
    dR: Matrix of displacements; `ndarray(shape=[..., spatial_dim])`.
  Returns:
    Matrix of squared distances; `ndarray(shape=[...])`.
  """
  return jnp.sum(dR ** 2, axis=-1)


def distance(dR: Array) -> Array:
  """Computes distances.

  Args:
    dR: Matrix of displacements; `ndarray(shape=[..., spatial_dim])`.
  Returns:
    Matrix of distances; `ndarray(shape=[...])`.
  """
  dr = square_distance(dR)
  return safe_mask(dr > 0, jnp.sqrt, dr)


def periodic_shift(side: Box, R: Array, dR: Array) -> Array:
  """Shifts positions, wrapping them back within a periodic hypercube."""
  return jnp.mod(R + dR, side)


""" Spaces """


def free() -> Space:
  """Free boundary conditions."""
  def displacement_fn(Ra: Array, Rb: Array, perturbation: Optional[Array]=None,
                      **unused_kwargs) -> Array:
    dR = pairwise_displacement(Ra, Rb)
    if perturbation is not None:
      dR = raw_transform(perturbation, dR)
    return dR
  def shift_fn(R: Array, dR: Array, **unused_kwargs) -> Array:
    return R + dR
  return displacement_fn, shift_fn


def periodic(side: Box, wrapped: bool=True) -> Space:
  """Periodic boundary conditions on a hypercube of sidelength side.

  Args:
    side: Either a float or an ndarray of shape [spatial_dimension] specifying
      the size of each side of the periodic box.
    wrapped: A boolean specifying whether or not particle positions are
      remapped back into the box after each step
  Returns:
    `(displacement_fn, shift_fn)` tuple.
  """
  def displacement_fn(Ra: Array, Rb: Array,
                      perturbation: Optional[Array] = None,
                      **unused_kwargs) -> Array:
    if 'box' in unused_kwargs:
      raise UnexpectedBoxException(('`space.periodic` does not accept a box '
                                    'argument. Perhaps you meant to use '
                                    '`space.periodic_general`?'))
    dR = periodic_displacement(side, pairwise_displacement(Ra, Rb))
    if perturbation is not None:
      dR = raw_transform(perturbation, dR)
    return dR
  if wrapped:
    def shift_fn(R: Array, dR: Array, **unused_kwargs) -> Array:
      if 'box' in unused_kwargs:
        raise UnexpectedBoxException(('`space.periodic` does not accept a box '
                                      'argument. Perhaps you meant to use '
                                      '`space.periodic_general`?'))

      return periodic_shift(side, R, dR)
  else:
    def shift_fn(R: Array, dR: Array, **unused_kwargs) -> Array:
      if 'box' in unused_kwargs:
        raise UnexpectedBoxException(('`space.periodic` does not accept a box '
                                      'argument. Perhaps you meant to use '
                                      '`space.periodic_general`?'))
      return R + dR
  return displacement_fn, shift_fn


def periodic_general(box: Box,
                     fractional_coordinates: bool=True,
                     wrapped: bool=True) -> Space:
  """Periodic boundary conditions on a parallelepiped.

  This function defines a simulation on a parallelepiped, :math:`X`, formed by
  applying an affine transformation, :math:`T`, to the unit hypercube
  :math:`U = [0, 1]^d` along with periodic boundary conditions across all
  of the faces.

  Formally, the space is defined such that :math:`X = {Tu : u \in [0, 1]^d}`.

  The affine transformation, :math:`T`, can be specified in a number of different
  ways. For a parallelepiped that is: 1) a cube of side length :math:`L`, the affine
  transformation can simply be a scalar; 2) an orthorhombic unit cell can be
  specified by a vector `[Lx, Ly, Lz]` of lengths for each axis; 3) a general
  triclinic cell can be specified by an upper triangular matrix.

  There are a number of ways to parameterize a simulation on :math:`X`.
  `periodic_general` supports two parametrizations of :math:`X` that can be selected
  using the `fractional_coordinates` keyword argument.

    1) When `fractional_coordinates=True`, particle positions are stored in the
       unit cube, :math:`u\in U`. Here, the displacement function computes the
       displacement between :math:`x, y \in X` as :math:`d_X(x, y) = Td_U(u, v)` where
       :math:`d_U` is the displacement function on the unit cube, :math:`U`, :math:`x = Tu`, and
       :math:`v = Tv` with :math:`u, v \in U`. The derivative of the displacement function
       is defined so that derivatives live in :math:`X` (as opposed to being
       backpropagated to :math:`U`). The shift function, `shift_fn(R, dR)` is defined
       so that :math:`R` is expected to lie in :math:`U` while :math:`dR` should lie in :math:`X`. This
       combination enables code such as `shift_fn(R, force_fn(R))` to work as
       intended.

    2) When `fractional_coordinates=False`, particle positions are stored in
       the parallelepiped :math:`X`. Here, for :math:`x, y \in X`, the displacement function
       is defined as :math:`d_X(x, y) = Td_U(T^{-1}x, T^{-1}y)`. Since there is an
       extra multiplication by :math:`T^{-1}`, this parameterization is typically
       slower than `fractional_coordinates=False`. As in 1), the displacement
       function is defined to compute derivatives in :math:`X`. The shift function
       is defined so that :math:`R` and :math:`dR` should both lie in :math:`X`.

  Example:
  
  .. code-block:: python

     from jax import random
     side_length = 10.0
     disp_frac, shift_frac = periodic_general(side_length,
                                               fractional_coordinates=True)
     disp_real, shift_real = periodic_general(side_length,
                                               fractional_coordinates=False) 

     # Instantiate random positions in both parameterizations.
     R_frac = random.uniform(random.PRNGKey(0), (4, 3))
     R_real = side_length * R_frac

     # Make some shift vectors.
     dR = random.normal(random.PRNGKey(0), (4, 3))

     disp_real(R_real[0], R_real[1]) == disp_frac(R_frac[0], R_frac[1])
     transform(side_length, shift_frac(R_frac, 1.0)) == shift_real(R_real, 1.0)

  It is often desirable to deform a simulation cell either: using a finite
  deformation during a simulation, or using an infinitesimal deformation while
  computing elastic constants. To do this using fractional coordinates, we can
  supply a new affine transformation as `displacement_fn(Ra, Rb, box=new_box)`.
  When using real coordinates, we can specify positions in a space :math:`X` defined
  by an affine transformation :math:`T` and compute displacements in a deformed space
  :math:`X'` defined by an affine transformation :math:`T'`. This is done by writing
  `displacement_fn(Ra, Rb, new_box=new_box)`.

  There are a few caveats when using `periodic_general`. `periodic_general`
  uses the minimum image convention, and so it will fail for potentials whose
  cutoff is longer than the half of the side-length of the box. It will also
  fail to find the correct image when the box is too deformed. We hope to add a
  more robust box for small simulations soon (TODO) along with better error
  checking. In the meantime caution is recommended.

  Args:
    box: A `(spatial_dim, spatial_dim)` affine transformation.
    fractional_coordinates: A boolean specifying whether positions are stored
      in the parallelepiped or the unit cube.
    wrapped: A boolean specifying whether or not particle positions are
      remapped back into the box after each step
  Returns:
    `(displacement_fn, shift_fn)` tuple.
  """
  inv_box = inverse(box)

  def displacement_fn(Ra, Rb, perturbation=None, **kwargs):
    _box, _inv_box = box, inv_box

    if 'box' in kwargs:
      _box = kwargs['box']

      if not fractional_coordinates:
        _inv_box = inverse(_box)

    if 'new_box' in kwargs:
      _box = kwargs['new_box']

    if not fractional_coordinates:
      Ra = transform(_inv_box, Ra)
      Rb = transform(_inv_box, Rb)

    dR = periodic_displacement(f32(1.0), pairwise_displacement(Ra, Rb))
    dR = transform(_box, dR)

    if perturbation is not None:
      dR = raw_transform(perturbation, dR)

    return dR

  def u(R, dR):
    if wrapped:
      return periodic_shift(f32(1.0), R, dR)
    return R + dR

  def shift_fn(R, dR, **kwargs):
    if not fractional_coordinates and not wrapped:
      return R + dR

    _box, _inv_box = box, inv_box
    if 'box' in kwargs:
      _box = kwargs['box']
      _inv_box = inverse(_box)

    if 'new_box' in kwargs:
      _box = kwargs['new_box']

    dR = transform(_inv_box, dR)
    if not fractional_coordinates:
      R = transform(_inv_box, R)

    R = u(R, dR)

    if not fractional_coordinates:
      R = transform(_box, R)
    return R

  return displacement_fn, shift_fn


# Helpers for Shearing
# --------------------------------------
def _canonical_box_matrix(b: Box) -> Box:
  """Convert a box specification (scalar/vector/matrix) into a matrix."""
  b = jnp.asarray(b)
  if jnp.ndim(b) == 0:
    print("Warning: treating scalar 'box' as 3D by default; provide an explicit box to select 2D.")
    dim = 3
    return jnp.diag(jnp.ones((dim,), dtype=b.dtype) * b).astype(b.dtype)
  if jnp.ndim(b) == 1:
    return jnp.diag(b).astype(b.dtype)
  if jnp.ndim(b) == 2:
    return b
  raise ValueError("Box must be a scalar, vector, or matrix.")


def _shear_planes_for_dim(dim: int) -> Tuple[str, ...]:
  if dim < 2:
    raise ValueError("shearing requires a box of dimension >= 2 (2x2 or 3x3).")
  return ('xy',) if dim == 2 else ('xy', 'xz', 'yz')


@dataclass
class ShearSchedule:
  planes: Tuple[str, ...]
  fn_map: Dict[str, Callable[[Array], Array]]


def _canonicalize_shear_schedule(schedule, planes: Tuple[str, ...]) -> ShearSchedule:
  """Normalize a user-provided shear schedule into a per-plane callable map."""
  if schedule is None:
    return ShearSchedule(planes=planes, fn_map={})
  if callable(schedule):
    return ShearSchedule(planes=planes, fn_map={'xy': schedule})
  if isinstance(schedule, dict):
    fn_map = {k: v for k, v in schedule.items() if k in planes and v is not None}
    return ShearSchedule(planes=planes, fn_map=fn_map)
  raise ValueError("shear_schedule must be a callable or a dict mapping planes to callables.")


def _compute_gammas(schedule: ShearSchedule,
                    *,
                    t=None,
                    gamma=None,
                    gamma_xy=None,
                    gamma_xz=None,
                    gamma_yz=None,
                    remap: bool = False) -> Dict[str, Array]:
  """Return instantaneous shear values per plane with overrides and wrapping."""
  planes = schedule.planes
  g = {}

  def _as_float_array(value):
    arr = jnp.asarray(value)
    dtype = jnp.result_type(arr, f32)
    return arr.astype(dtype)

  def _reduce_gamma(value):
    gamma_arr = _as_float_array(value)
    half = jnp.asarray(0.5, dtype=gamma_arr.dtype)
    return gamma_arr - jnp.floor(gamma_arr + half)

  if gamma is not None:
    if isinstance(gamma, dict):
      for k in planes:
        if k in gamma:
          g[k] = _as_float_array(gamma[k])
    else:
      if 'xy' in planes:
        g['xy'] = _as_float_array(gamma)

  for k, val in (('xy', gamma_xy), ('xz', gamma_xz), ('yz', gamma_yz)):
    if val is not None and k in planes:
      g[k] = _as_float_array(val)

  missing = [k for k in planes if k not in g]
  if missing:
    if t is None:
      raise ValueError("Either gamma/gamma_* or t must be provided.")
    t_val = _as_float_array(t)
    for k in missing:
      fn = schedule.fn_map.get(k, None)
      g[k] = (
        _as_float_array(fn(t_val))
        if fn is not None
        else jnp.zeros((), dtype=t_val.dtype)
      )
  elif remap:
    # No missing planes and remap requested: early return after wrapping.
    return {k: _reduce_gamma(v) for k, v in g.items()}

  if remap:
    g = {k: _reduce_gamma(v) for k, v in g.items()}
  return g
# --------------------------------------

def shear_remap_fractional_positions(R: Array,
                                     m_xy,
                                     m_xz=0,
                                     m_yz=0,
                                     dim: Optional[int] = None) -> Array:
  """Lees-Edwards remap of fractional positions after the tilt flips.

  When the reduced shear strain of `shearing(..., remap=True)` jumps by the
  integers `(m_xy, m_xz, m_yz)` (from +1/2 to -1/2 for `m_xy = 1`), the same
  real positions have fractional coordinates `x -> x + m_xy y + (m_xz + m_xy
  m_yz) z`, `y -> y + m_yz z`, wrapped into `[0, 1)`. This is the unimodular
  change of basis applied by the shear integrators in `simulate`; drivers that
  update a neighbour list before calling `apply_fn` must apply the same map.

  Args:
    R: Fractional positions, shape `[n, dim]`.
    m_xy, m_xz, m_yz: Integer changes of the flip counts (scalars).
    dim: Spatial dimension; defaults to `R.shape[-1]`. In 2D only `m_xy` is used.

  Returns:
    Remapped fractional positions; `R` unchanged when all counts are zero.
  """
  if dim is None:
    dim = R.shape[-1]
  if dim >= 3:
    mxy = jnp.asarray(m_xy, R.dtype)
    mxz = jnp.asarray(m_xz, R.dtype)
    myz = jnp.asarray(m_yz, R.dtype)

    def _apply_3d_remap(Rin):
      add_x = mxy * Rin[:, 1] + (mxz + mxy * myz) * Rin[:, 2]
      add_y = myz * Rin[:, 2]
      Rout = Rin.at[:, 0].add(add_x).at[:, 1].add(add_y)
      return jnp.mod(Rout, 1.0)

    any_flip = (jnp.not_equal(m_xy, 0) |
                jnp.not_equal(m_xz, 0) |
                jnp.not_equal(m_yz, 0))
    return lax.cond(any_flip, _apply_3d_remap, lambda Rin: Rin, R)

  mxy = jnp.asarray(m_xy, R.dtype)

  def _apply_2d_remap(Rin):
    Rout = Rin.at[:, 0].add(mxy * Rin[:, 1])
    return jnp.mod(Rout, 1.0)

  any_flip = jnp.not_equal(m_xy, 0)
  return lax.cond(any_flip, _apply_2d_remap, lambda Rin: Rin, R)


# Exact (step-indexed) Lees-Edwards strain schedule
# --------------------------------------
# Largest denominator of the strain per step. The reduced tilt r = n / q < 1/2
# must stay at least a few float32 ulps below 1/2 after the box product
# r * L / L, or `partition.neighbor_list` (which recomputes the flip count as
# floor(H[0, 1] / L + 1/2)) sees a spurious flip; q >= 2**23 fails that.
MAX_STRAIN_DENOMINATOR = 2**22
_INT32_MAX = 2**31 - 1
_TIE_TILT = onp.nextafter(onp.float32(-0.5), onp.float32(0.0))


def _exact_fraction(value, name: str) -> Fraction:
  """Exact rational value of a decimal input (`1e-4` is exactly 1/10000)."""
  if isinstance(value, Fraction):
    return value
  if isinstance(value, bool):
    raise TypeError(f'{name} must be a number or a decimal string.')
  if isinstance(value, (int, onp.integer)):
    return Fraction(int(value))
  if isinstance(value, str):
    return Fraction(value.strip())
  if isinstance(value, (float, onp.floating)):
    # repr is the shortest decimal that round-trips, i.e. what the user typed.
    return Fraction(repr(float(value)))
  raise TypeError(f'{name} must be a number, a decimal string or a Fraction; '
                  f'got {type(value).__name__}.')


@dataclass(frozen=True)
class IntegerShearSchedule:
  """Exact Lees-Edwards flip count and reduced tilt for steady simple shear.

  The xy strain after global step `k` is `gamma_k = k p / q`, where `p / q` is
  the strain per step `rate * dt` as a reduced fraction. With integer
  arithmetic on the step counter,

    m_k = floor(gamma_k + 1/2) = (2 p k + q) // (2 q)   (flip count),
    n_k = p k - q m_k  in [-q/2, q/2),
    r_k = float32(n_k) / float32(q)  (reduced tilt, correctly rounded),

  so `gamma_k = m_k + r_k` with `r_k` in `[-1/2, 1/2)`. Every consumer that
  calls this schedule gets the same `m_k` (bitwise, in any compiled context),
  so the box flip and the position remap cannot disagree, which they can when
  each computes `floor(rate * t + 1/2)` from a float32 time. The flip happens
  when `gamma` reaches `j + 1/2`; at that exact tie `r_k = -1/2` is replaced by
  the next float32 towards zero, `-0.49999997`, so `r_k` stays strictly inside
  `(-1/2, 1/2)`. Only the xy plane is sheared (`xz`, `yz` stay zero).

  Call the schedule with the integrator's local step counter `state.step`:
  `m, r = schedule(step)` evaluates global step `k = step0 + step`. A restarted
  run is given `step0 = ` the global step stored in its checkpoint, so it
  continues the same integer sequence.

  Attributes:
    rate: Shear rate (exact rational; for a = kT = D0 = 1 this is Pe).
    dt: Time step (exact rational).
    p, q: Strain per step `rate * dt = p / q` in lowest terms.
    step0: Global step of local step 0.
    max_step: Largest global step for which the int32 arithmetic is exact
      (`2 |p| k + q < 2**31`). Beyond it the schedule returns `r = nan`.
  """
  rate: Fraction
  dt: Fraction
  p: int
  q: int
  step0: int
  max_step: int

  @property
  def strain_per_step(self) -> Fraction:
    return Fraction(self.p, self.q)

  @property
  def strain_rate(self) -> float:
    """The shear rate as a Python float (use `float32` on device)."""
    return float(self.rate)

  def global_step(self, step) -> int:
    """Global step `step0 + step` (host-side, Python int)."""
    return self.step0 + int(step)

  def strain(self, step) -> float:
    """Exact unreduced strain at local `step` (host-side float64, for output)."""
    return float(Fraction(self.p * self.global_step(step), self.q))

  def time(self, step) -> float:
    """Exact time `global_step * dt` (host-side float64, for output)."""
    return float(self.global_step(step) * self.dt)

  def restart(self, step0: int, max_step: Optional[int] = None
              ) -> 'IntegerShearSchedule':
    """The same schedule with local step 0 at global step `step0`."""
    return integer_shear_schedule(self.rate, self.dt, step0=step0,
                                  max_step=max_step)

  def __call__(self, step) -> Tuple[Array, Array]:
    """Flip count `m` (int32) and reduced tilt `r` (float32) at local `step`.

    Works eagerly and under `jit`/`scan`/`fori_loop`; `step` may be traced.
    """
    k = jnp.asarray(step).astype(jnp.int32) + jnp.int32(self.step0)
    p = jnp.int32(self.p)
    q = jnp.int32(self.q)
    m = (jnp.int32(2) * p * k + q) // (jnp.int32(2) * q)
    n = p * k - q * m
    # Correctly rounded n / q in every context. Under jit XLA rewrites a
    # division by a *constant* into a multiplication by its rounded reciprocal
    # (up to 1.5 ulp, and different from the eager result); the barrier hides
    # the constant so a true IEEE division is always emitted.
    q_float = lax.optimization_barrier(jnp.float32(self.q))
    r = n.astype(jnp.float32) / q_float
    if self.q % 2 == 0:
      r = jnp.where(n == jnp.int32(-(self.q // 2)), jnp.float32(_TIE_TILT), r)
    r = jnp.where(k > jnp.int32(self.max_step), jnp.float32(jnp.nan), r)
    return m, r

  def shear_kwargs(self, step, dim: int = 3) -> Dict[str, Array]:
    """Box keyword arguments of `shearing` at local `step` (reduced tilt).

    `box_of(**schedule.shear_kwargs(step))` is the integrators' box at that
    step; never use `box_of(t=...)` with this schedule.
    """
    _, r = self(step)
    if dim >= 3:
      zero = jnp.zeros((), jnp.float32)
      return {'gamma_xy': r, 'gamma_xz': zero, 'gamma_yz': zero}
    return {'gamma': r}

  def flip(self, step) -> Array:
    """Change of the flip count from local `step` to `step + 1` (int32)."""
    step = jnp.asarray(step).astype(jnp.int32)
    return self(step + jnp.int32(1))[0] - self(step)[0]

  def remap(self, R: Array, step) -> Array:
    """Fractional positions `R` at local `step` re-expressed after the flip
    (if any) to `step + 1`: what the integrator's `apply_fn` does to its
    positions before moving them. Use it before a neighbour-list update."""
    return shear_remap_fractional_positions(R, self.flip(step), 0, 0)

  def as_shear_vector_schedule(self) -> Callable[[Array], Tuple[Array, ...]]:
    """Float `t -> (rate t, 0, 0)` for Ewald-parameter estimators only.

    `estimate_rpy_params(..., shear_remap=True)` never evaluates it (it bounds
    the reduced strain by 1/2); it must not drive a box or a remap.
    """
    rate = float(self.rate)
    return lambda t: (rate * t, 0.0 * t, 0.0 * t)


def integer_shear_schedule(rate, dt, step0: int = 0,
                           max_step: Optional[int] = None
                           ) -> IntegerShearSchedule:
  """Build an exact, step-indexed Lees-Edwards schedule for simple shear.

  Args:
    rate: Shear rate `gdot` (strain per unit time). Pass the decimal the user
      chose, as a number or a string (`'0.25'`, `5`, `'1e-4'`); floats are
      read through their shortest repr, so `1e-4` is exactly 1/10000.
    dt: Time step, same conventions.
    step0: Global step at which this (possibly restarted) run starts.
    max_step: Largest global step the run will reach. Checked against the
      int32 limit `2 |p| max_step + q < 2**31`; give it so that a run that is
      too long fails here rather than at step `schedule.max_step`.

  Returns:
    An `IntegerShearSchedule`; `schedule(step) -> (m_xy, r_xy)`.

  Raises:
    ValueError: if `rate * dt` has a denominator of `2**22` or more, or the run
      would overflow int32.
  """
  rate_f = _exact_fraction(rate, 'rate')
  dt_f = _exact_fraction(dt, 'dt')
  if dt_f <= 0:
    raise ValueError('integer_shear_schedule: dt must be positive.')
  step0 = int(step0)
  if step0 < 0:
    raise ValueError('integer_shear_schedule: step0 must be non-negative.')
  per_step = rate_f * dt_f
  p, q = per_step.numerator, per_step.denominator
  if q >= MAX_STRAIN_DENOMINATOR:
    raise ValueError(
        f'integer_shear_schedule: the strain per step rate*dt = {p}/{q} has a '
        f'denominator >= 2**22. Pass rate and dt as short decimals (e.g. '
        f'"0.25", "1e-4"), not float32 values.')
  limit = (_INT32_MAX - q) // (2 * abs(p)) if p != 0 else _INT32_MAX
  limit = min(limit, _INT32_MAX)
  if max_step is not None and int(max_step) > limit:
    raise ValueError(
        f'integer_shear_schedule: max_step = {int(max_step)} exceeds the int32 '
        f'limit {limit} for rate*dt = {p}/{q} (2|p|k + q < 2**31).')
  if step0 > limit:
    raise ValueError(
        f'integer_shear_schedule: step0 = {step0} exceeds the int32 limit '
        f'{limit}.')
  return IntegerShearSchedule(rate=rate_f, dt=dt_f, p=p, q=q, step0=step0,
                              max_step=limit)


def shearing(box: Box,
             shear_schedule: Optional[Union[Callable[[Array], Array], dict]] = None,
             fractional_coordinates: bool = True,
             remap: bool = False,
             keep_base_xy: bool = True):
  """
  Time-dependent shear-periodic boundary conditions in 2D/3D.

  Provide either a single function (applied to 'xy') or a dict
  `{'xy': f_xy, 'xz': f_xz, 'yz': f_yz}`. For each plane `(i, j)` present,
  `H[i, j] = (keep? H[i, j] : 0) + gamma_ij(t) * H[j, j]`.

  Args:
    box: Base box (scalar, vector, or upper-triangular matrix).
    shear_schedule: Function or dict of functions of time returning shear strain.
    fractional_coordinates: If True, positions live in [0,1)^d and displacements
      are REAL; if False, positions and displacements are REAL.
    remap: If True, wrap gamma into [-0.5, 0.5) to keep the box conditioned
      (requires remapping fractional coords when the basis flips).
    keep_base_xy: If True, preserve existing off-diagonals of the base box.

  kwargs for displacement/shift/box_fn:
    - t: time (float) used with shear_schedule.
    - gamma or gamma_xy/gamma_xz/gamma_yz: overrides that skip the schedule.
    - box: optional physical box override (scalar/vector/matrix).

  Examples:
    shearing(box, shear_schedule=lambda t: rate * t)              # simple xy
    shearing(box, shear_schedule={'xy': f_xy, 'xz': f_xz})        # multi-plane

  For long steady-shear runs in float32 use `integer_shear_schedule` instead
  of a float schedule: build the space with `shear_schedule=None`, pass the
  schedule to the integrator (`strain_schedule=`), and get boxes from
  `box_of(**schedule.shear_kwargs(step))`, never from `box_of(t=...)`.
  Different compiled code paths can round `rate * t` differently, and near a
  half-integer strain they then disagree on whether the reduced box flipped.
  """

  base = _canonical_box_matrix(box)
  dim = base.shape[0]
  planes = _shear_planes_for_dim(dim)
  schedule = _canonicalize_shear_schedule(shear_schedule, planes)

  used_planes = set(schedule.fn_map.keys())
  if 'xy' in used_planes and base[1, 1] <= 0.0:
    raise ValueError("shearing requires positive length along y (base[1,1] > 0).")
  if dim >= 3 and any(p in used_planes for p in ('xz', 'yz')) and base[2, 2] <= 0.0:
    raise ValueError("shearing requires positive length along z (base[2,2] > 0) for xz/yz planes.")

  if not fractional_coordinates:
    print("Warning: shearing with fractional_coordinates=False is not tested much.")

  def _box_of(**kwargs) -> Box:
    """Current sheared box from base parameters and schedule/overrides."""
    b = _canonical_box_matrix(kwargs.get('box', base))
    b = b.astype(jnp.result_type(b, f32))
    gammas = _compute_gammas(
        schedule,
        t=kwargs.get('t', None),
        gamma=kwargs.get('gamma', None),
        gamma_xy=kwargs.get('gamma_xy', None),
        gamma_xz=kwargs.get('gamma_xz', None),
        gamma_yz=kwargs.get('gamma_yz', None),
        remap=remap)

    updates = [((0, 1), 'xy'), ((0, 2), 'xz'), ((1, 2), 'yz')]
    for (i, j), key in updates:
      if key in gammas and b.shape[0] > j:
        base_off = b[i, j] if keep_base_xy else f32(0.0)
        b = b.at[i, j].set(base_off + gammas[key] * b[j, j])
    return b

  disp_pg, shift_pg = periodic_general(
      base,
      fractional_coordinates=fractional_coordinates,
      wrapped=True)

  def _current_box(kwargs: dict) -> Tuple[Box, dict]:
    """Resolve the physical box from kwargs, canonicalizing overrides."""
    kw = dict(kwargs)
    if 'box' in kw:
      return _canonical_box_matrix(kw.pop('box')), kw
    return _box_of(**kw), kw

  def displacement_fn(Ra, Rb, **kwargs):

    H, kwargs_no_box = _current_box(kwargs)

    def _single(a, b):
      return disp_pg(a, b, box=H, **kwargs_no_box) #type: ignore

    if Ra.ndim == 1:
      return _single(Ra, Rb)

    # Allow batched inputs (e.g., shape [N, dim]) by vmapping over leading axes.
    lead_shape = Ra.shape[:-1]
    a_flat = jnp.reshape(Ra, (-1, Ra.shape[-1]))
    b_flat = jnp.reshape(Rb, (-1, Rb.shape[-1]))
    d_flat = jax.vmap(_single)(a_flat, b_flat)
    return jnp.reshape(d_flat, lead_shape + (Ra.shape[-1],))

  def shift_fn(R, dR, **kwargs):

    H, kwargs_no_box = _current_box(kwargs)

    return shift_pg(R, dR, box=H, **kwargs_no_box) #type: ignore

  # Return the usual (displacement, shift), plus a helper to get the box at time t.
  return displacement_fn, shift_fn, _box_of


def metric(displacement: DisplacementFn) -> MetricFn:
  """Takes a displacement function and creates a metric."""
  return lambda Ra, Rb, **kwargs: distance(displacement(Ra, Rb, **kwargs)) # type: ignore


def map_product(metric_or_displacement: DisplacementOrMetricFn
                ) -> DisplacementOrMetricFn:
  """Vectorizes a metric or displacement function over all pairs."""
  return vmap(vmap(metric_or_displacement, (0, None), 0), (None, 0), 0)


def map_bond(metric_or_displacement: DisplacementOrMetricFn
             ) -> DisplacementOrMetricFn:
  """Vectorizes a metric or displacement function over bonds."""
  return vmap(metric_or_displacement, (0, 0), 0)


def map_neighbor(metric_or_displacement: DisplacementOrMetricFn
                 ) -> DisplacementOrMetricFn:
  """Vectorizes a metric or displacement function over neighborhoods."""
  def wrapped_fn(Ra, Rb, **kwargs):
    return vmap(vmap(metric_or_displacement, (0, None)))(Rb, Ra, **kwargs)
  return wrapped_fn


def canonicalize_displacement_or_metric(displacement_or_metric):
  """Checks whether or not a displacement or metric was provided."""
  for dim in range(1, 4):
    try:
      R = ShapedArray((dim,), f32)
      dR_or_dr = eval_shape(displacement_or_metric, R, R, t=0)
      if len(dR_or_dr.shape) == 0:
        return displacement_or_metric
      else:
        return metric(displacement_or_metric)
    except TypeError:
      continue
    except ValueError:
      continue
  raise ValueError(
    'Canonicalize displacement not implemented for spatial dimension larger'
    'than 4.')


def remap_fractional_positions(Rf: Array, old_box: Box, new_box: Box) -> Array:
  """Remap fractional coordinates from old_box to new_box preserving real pos.

  Given fractional positions Rf defined with respect to old_box (upper-triangular
  or diagonal), return fractional positions Rf' with respect to new_box such that
  old_box @ Rf ≡ new_box @ Rf' (mod lattice vectors), and wrap Rf' into [0,1)^d.

  This is useful when using shearing with remap=True: when the box basis flips
  at gamma crossing a half-integer, map the fractional coordinates accordingly
  to avoid discontinuities in real space.
  """
  def _as_matrix(b, dim):
    arr = jnp.asarray(b)
    if arr.ndim == 0:
      return jnp.diag(jnp.ones((dim,), dtype=arr.dtype)) * arr
    if arr.ndim == 1:
      return jnp.diag(arr)
    return arr

  dim = Rf.shape[-1]
  H_old = _as_matrix(old_box, dim)
  H_new = _as_matrix(new_box, dim)
  R_real = transform(H_old, Rf)
  Rf_new = transform(jnp.linalg.inv(H_new), R_real)
  # Wrap into [0,1)
  return Rf_new - jnp.floor(Rf_new)
