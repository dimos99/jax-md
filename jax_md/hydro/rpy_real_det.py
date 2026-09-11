"""Real-space RPY mobility (M^r) with closed-form kernels.

The production force-only operator uses dimensional unequal-radius transverse
and longitudinal scalars assembled from one spherical-shell master function.
The legacy ``F1F2_closed_form`` and ``Mr_pair_block`` helpers remain available
for monodisperse compatibility and regression tests.

Periodic images are summed over a lattice hypercube L ∈ {-N,…,N}^d with
N ≥ ⌈2·r_cut / σ_min(Box)⌉, and pair-level masking enforces |r_ij + L| < r_cut.

References
----------
[1] Fiore et al., J. Chem. Phys. 146, 124116 (2017).
[2] Fiore, PhD Thesis, MIT (2019).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import errors as jax_errors
from functools import partial

from typing import Callable, Optional

from jax_md import dataclasses, partition, space
from jax import ops
from jax_md.hydro.rpy_real_det_helpers import (
    REAL_DTYPE,
    PAIR_EPS_FRACTION_OF_DIAMETER,
    F1F2_closed_form,
    Mr_self,
    polydisperse_real_fg,
    polydisperse_real_self,
    free_space_polydisperse_fg,
    current_box_matrix,
    canonicalize_box_matrix,
)
from jax_md.hydro.rpy_real_lattice_helpers import (
    RealSpaceMode,
    _validate_real_space_mode,
    _neighbor_box_from_matrix,
    _is_traced_value,
    _box_fn_supports_shear_kwargs,
    _worst_case_shear_neighbor_box,
    _compute_lattice_indices,
    _is_min_image_safe,
    _select_real_space_core,
)


I3 = jnp.eye(3, dtype=REAL_DTYPE) # 3x3 identity matrix


@dataclasses.dataclass
class RealSpaceState:
    """State for the real-space mobility operator.

    This container threads the bookkeeping needed to apply the real-space
    mobility across timesteps without rebuilding everything. It stores:

    - ``neighbors``: the neighbor list (Dense/Sparse/OrderedSparse).
    - ``lattice_indices`` / ``zero_image_index``: periodic image shifts for the
      real-space Ewald sum.
    - ``box_matrix``: current box transform used for real↔fractional conversion.
    - ``fractional_coordinates``: whether incoming positions are fractional
      (``True``) or already in real space (``False``); the matvec converts using
      this flag.
    - ``core_fn``: JIT-compiled matvec that consumes the above.
    """

    neighbors: Optional[partition.NeighborList]
    lattice_indices: jnp.ndarray
    zero_image_index: int
    box_matrix: jnp.ndarray
    radii: Optional[jnp.ndarray] = None
    jacobi_diagonal: Optional[jnp.ndarray] = None
    fractional_coordinates: bool = dataclasses.field(default=True, metadata={'static': True})
    core_fn: Optional[Callable] = dataclasses.field(default=None, metadata={'static': True})


def _positions_to_real(positions: jnp.ndarray,
                       box_matrix: jnp.ndarray,
                       fractional_coordinates: bool) -> jnp.ndarray:
    """Convert positions to real coordinates when provided in fractional form."""
    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    if fractional_coordinates:
        return space.transform(box_matrix, positions)
    return positions

@partial(jax.jit, static_argnums=(1,2,3))
def Mr_pair_block(r_vec, a, xi, eta):
    """
    Given separation vector r_vec (R^3), return 3x3 block M^r_ij.
    
    Parameters
    ----------
    r_vec : (3,) array
        Separation vector
    a : float
        Sphere radius
    xi : float
        Ewald splitting parameter
    eta : float
        Fluid viscosity
        
    Returns
    -------
    Mr : (3,3) array
        Real-space mobility block
    """
    # Compute separation related quantities.
    r2 = jnp.dot(r_vec, r_vec)
    pair_eps = jnp.asarray((2.0 * a) * PAIR_EPS_FRACTION_OF_DIAMETER, dtype=r_vec.dtype)
    pair_eps2 = pair_eps * pair_eps
    tiny_pair = r2 <= pair_eps2
    safe_r = jnp.sqrt(jnp.maximum(r2, pair_eps2))
    rhat = jnp.where(tiny_pair, jnp.zeros_like(r_vec), r_vec / safe_r)
    rhat_outer = jnp.outer(rhat, rhat)
    # Get mobility coefficients (Appx. A of Fiore et al.)
    F1, F2 = F1F2_closed_form(safe_r, a, xi)
    
    prefactor = 1.0 / (6.0 * jnp.pi * eta * a)
    anisotropic = prefactor * (F1 * (I3 - rhat_outer) + F2 * rhat_outer)
    # Near exact overlap, use an isotropic contraction evaluated at r=0+eps.
    F_iso = (2.0 * F1 + F2) / 3.0
    isotropic = prefactor * F_iso * I3
    return jnp.where(tiny_pair, isotropic, anisotropic)


def _build_pair_contrib_fn(xi: float, eta: float):
    """Build dimensional polydisperse pairwise contraction helpers."""

    def pair_contrib(rij, r2, mask, forces, a_i, a_j):
        """Fused mobility·force contraction for arbitrary neighbor shapes.

        ``a_i`` / ``a_j`` are never masked: padded edges still index a real
        particle, so the radii are always positive and finite. Leaving them
        unmasked also keeps the radius-only quantities (``pair_eps2`` and the
        isotropic limit) at the radii’s own shape, so the lattice kernel
        evaluates them once per edge instead of once per periodic image.
        """
        pair_eps = (a_i + a_j) * PAIR_EPS_FRACTION_OF_DIAMETER
        pair_eps2 = pair_eps * pair_eps
        safe_r = jnp.where(mask, jnp.sqrt(jnp.maximum(r2, pair_eps2)), 1.0)
        rhat = jnp.where(mask[..., None], rij / safe_r[..., None], 0.0)

        F, G = polydisperse_real_fg(safe_r, a_i, a_j, xi, eta)
        F = jnp.where(mask, F, 0.0)
        G = jnp.where(mask, G, 0.0)

        rhat_dot_f = jnp.einsum("...i,...i->...", rhat, forces)
        anisotropic = (F[..., None] * forces +
                       (G - F)[..., None] * rhat_dot_f[..., None] * rhat)
        F_iso = polydisperse_real_self(a_i, a_j, xi, eta)
        isotropic = F_iso[..., None] * forces
        tiny_pairs = mask & (r2 <= pair_eps2)
        return jnp.where(tiny_pairs[..., None], isotropic, anisotropic)

    return pair_contrib


def _sum_by_receiver(contrib, receivers, N, dense_rows):
    """Accumulate per-edge contributions onto their receiving particle.

    ``dense_rows`` is ``(N, max_neighbors)`` when the edge list came from a
    Dense neighbor list, whose receivers are ``repeat(arange(N), max_neighbors)``.
    The segment sum is then a contiguous row reduction, so writing it as one
    avoids emitting a scatter over the whole neighbor capacity.
    """
    if dense_rows is None:
        return ops.segment_sum(contrib, receivers, N)
    return contrib.reshape(dense_rows + contrib.shape[1:]).sum(axis=1)


def _build_mr_core_lattice(
    xi: float,
    eta: float,
    rcut2: float,
    neighbor_format: partition.NeighborListFormat,
    fractional_coordinates: bool,
    delta_cut: Optional[float] = None,
) -> Callable[..., jnp.ndarray]:
    """Build the original lattice-image real-space kernel."""
    pair_contrib = _build_pair_contrib_fn(xi, eta)
    include_ordered_backflow = neighbor_format is partition.NeighborListFormat.OrderedSparse
    uses_sparse = partition.is_sparse(neighbor_format)

    @jax.jit
    def core(
        positions: jnp.ndarray,
        forces: jnp.ndarray,
        neighbor_idx: jnp.ndarray,
        neighbor_mask: jnp.ndarray,
        box_matrix: jnp.ndarray,
        lattice_indices: jnp.ndarray,
        zero_image_index: int,
        radii: jnp.ndarray,
    ) -> jnp.ndarray:
        positions = jnp.asarray(positions)
        forces = jnp.asarray(forces)
        neighbor_idx = jnp.asarray(neighbor_idx, dtype=jnp.int32)
        neighbor_mask = jnp.asarray(neighbor_mask, dtype=bool)
        box_matrix = jnp.asarray(box_matrix)
        lattice_indices = jnp.asarray(lattice_indices, dtype=jnp.int32)
        zero_image_index = jnp.int32(zero_image_index)
        radii = jnp.asarray(radii, dtype=REAL_DTYPE)

        x_real = _positions_to_real(positions, box_matrix, fractional_coordinates)
        lattice_vecs = lattice_indices @ box_matrix.T
        N = x_real.shape[0]
        n_images = lattice_vecs.shape[0]

        dtype = x_real.dtype
        self_term = polydisperse_real_self(radii, radii, xi, eta)

        if n_images == 0:
            return self_term[:, None] * forces

        zero_mask = (jnp.arange(n_images, dtype=jnp.int32) == zero_image_index)[None, :]
        lattice = lattice_vecs[None, :, :]
        velocities_init = self_term[:, None] * forces
        if include_ordered_backflow:
            # OrderedSparse contains only i < j edges. Add each particle's
            # nonzero periodic images separately, including when no pair edges
            # exist (e.g. a single particle in the box).
            r2_self = jnp.sum(lattice * lattice, axis=-1)
            mask_self = (~zero_mask) & (r2_self < rcut2)
            if delta_cut is not None:
                self_cut = 2.0 * radii[:, None] + jnp.asarray(delta_cut, dtype=dtype)
                mask_self = mask_self & (r2_self < self_cut * self_cut)

            def self_images(_):
                return pair_contrib(
                    lattice, r2_self, mask_self, forces[:, None, :],
                    radii[:, None], radii[:, None]).sum(axis=1)

            velocities_init = velocities_init + jax.lax.cond(
                jnp.any(mask_self), self_images,
                lambda _: jnp.zeros_like(velocities_init), operand=None)

        # --- Normalise all formats to a flat (capacity,) edge list ---
        if not uses_sparse:
            # Dense: neighbor_idx shape (N, max_K), neighbor_mask shape (N, max_K)
            if neighbor_idx.ndim == 1:
                neighbor_idx = neighbor_idx[:, None]
            if neighbor_mask.ndim == 1:
                neighbor_mask = neighbor_mask[:, None]
            max_neighbors = neighbor_idx.shape[1]
            if max_neighbors == 0:
                return velocities_init
            neighbor_idx_masked = jnp.where(neighbor_mask, neighbor_idx, 0)
            idx_i = jnp.arange(N, dtype=jnp.int32)
            receivers = jnp.repeat(idx_i, max_neighbors)
            senders = neighbor_idx_masked.ravel()
            flat_mask = neighbor_mask.ravel()
            dense_rows = (N, max_neighbors)
        else:
            # Sparse / OrderedSparse: neighbor_idx shape (2, capacity)
            if neighbor_idx.ndim == 1:
                neighbor_idx = neighbor_idx[None, :]
            if neighbor_mask.ndim == 0:
                neighbor_mask = jnp.broadcast_to(neighbor_mask, neighbor_idx.shape[1:])
            capacity = neighbor_idx.shape[1]
            if capacity == 0:
                return velocities_init
            receivers = jnp.where(neighbor_mask, neighbor_idx[0], 0)
            senders = jnp.where(neighbor_mask, neighbor_idx[1], 0)
            flat_mask = neighbor_mask
            dense_rows = None

        # --- Shared accumulation (lattice kernel) ---
        def _accumulate_sparse_batch(
            velocities: jnp.ndarray,
            receivers_batch: jnp.ndarray,
            senders_batch: jnp.ndarray,
            edge_mask_batch: jnp.ndarray,
            rows: Optional[tuple] = None,
        ) -> jnp.ndarray:
            xi_vec = x_real[receivers_batch][:, None, :]
            xj = x_real[senders_batch][:, None, :]
            rij = xj - xi_vec + lattice

            r2 = jnp.sum(rij * rij, axis=-1)
            within_rcut = r2 < rcut2
            a_i = radii[receivers_batch][:, None]
            a_j = radii[senders_batch][:, None]
            if delta_cut is not None:
                pair_cut = a_i + a_j + jnp.asarray(delta_cut, dtype=dtype)
                within_rcut = within_rcut & (r2 < pair_cut * pair_cut)
            is_self_edge = (receivers_batch == senders_batch)[:, None]
            primary_self = is_self_edge & zero_mask
            mask_pairs = edge_mask_batch[:, None] & (~primary_self) & within_rcut

            forces_senders = forces[senders_batch][:, None, :]
            contrib_i = pair_contrib(
                rij, r2, mask_pairs, forces_senders, a_i, a_j).sum(axis=1)
            velocities = velocities + _sum_by_receiver(
                contrib_i, receivers_batch, N, rows)

            if include_ordered_backflow:
                forces_receivers = forces[receivers_batch][:, None, :]
                contrib_j = pair_contrib(
                    rij, r2, mask_pairs, forces_receivers, a_i, a_j).sum(axis=1)
                velocities = velocities + ops.segment_sum(contrib_j, senders_batch, N)
            return velocities

        capacity = flat_mask.shape[0]
        pair_image_work = capacity * n_images
        pair_image_limit = 32_000_000

        if pair_image_work <= pair_image_limit:
            return _accumulate_sparse_batch(
                velocities_init, receivers, senders, flat_mask, dense_rows)

        chunk_size = max(1, pair_image_limit // max(n_images, 1))
        n_chunks = (capacity + chunk_size - 1) // chunk_size
        padded_capacity = n_chunks * chunk_size
        pad = padded_capacity - capacity

        receivers_padded = jnp.pad(receivers, (0, pad))
        senders_padded = jnp.pad(senders, (0, pad))
        mask_padded = jnp.pad(flat_mask, (0, pad), constant_values=False)

        receivers_chunks = receivers_padded.reshape((n_chunks, chunk_size))
        senders_chunks = senders_padded.reshape((n_chunks, chunk_size))
        mask_chunks = mask_padded.reshape((n_chunks, chunk_size))

        def _scan_body(velocities, chunk):
            receivers_chunk, senders_chunk, mask_chunk = chunk
            velocities = _accumulate_sparse_batch(
                velocities, receivers_chunk, senders_chunk, mask_chunk, None
            )
            return velocities, None

        velocities, _ = jax.lax.scan(
            _scan_body,
            velocities_init,
            (receivers_chunks, senders_chunks, mask_chunks),
        )
        return velocities

    return core


def _build_mr_core_min_image(
    xi: float,
    eta: float,
    rcut2: float,
    neighbor_format: partition.NeighborListFormat,
    fractional_coordinates: bool,
    delta_cut: Optional[float] = None,
) -> Callable[..., jnp.ndarray]:
    """Build a minimum-image real-space kernel (single image per pair)."""
    pair_contrib = _build_pair_contrib_fn(xi, eta)
    include_ordered_backflow = neighbor_format is partition.NeighborListFormat.OrderedSparse
    uses_sparse = partition.is_sparse(neighbor_format)

    @jax.jit
    def core(
        positions: jnp.ndarray,
        forces: jnp.ndarray,
        neighbor_idx: jnp.ndarray,
        neighbor_mask: jnp.ndarray,
        box_matrix: jnp.ndarray,
        lattice_indices: jnp.ndarray,
        zero_image_index: int,
        radii: jnp.ndarray,
    ) -> jnp.ndarray:
        del lattice_indices, zero_image_index
        positions = jnp.asarray(positions, dtype=REAL_DTYPE)
        forces = jnp.asarray(forces, dtype=REAL_DTYPE)
        neighbor_idx = jnp.asarray(neighbor_idx, dtype=jnp.int32)
        neighbor_mask = jnp.asarray(neighbor_mask, dtype=bool)
        box_matrix = jnp.asarray(box_matrix, dtype=REAL_DTYPE)
        dtype = forces.dtype
        radii = jnp.asarray(radii, dtype=REAL_DTYPE)
        self_term = polydisperse_real_self(radii, radii, xi, eta)

        if fractional_coordinates:
            positions_frac = positions
        else:
            inv_box = jnp.linalg.inv(box_matrix)
            positions_frac = space.transform(inv_box, positions)

        def _wrapped_frac_delta(delta_frac):
            return jnp.mod(delta_frac + 0.5, 1.0) - 0.5

        def _to_real(delta_frac):
            return space.transform(box_matrix, delta_frac)

        N = positions_frac.shape[0]

        # --- Normalise all formats to a flat (capacity,) edge list ---
        if not uses_sparse:
            # Dense: neighbor_idx shape (N, max_K), neighbor_mask shape (N, max_K)
            if neighbor_idx.ndim == 1:
                neighbor_idx = neighbor_idx[:, None]
            if neighbor_mask.ndim == 1:
                neighbor_mask = neighbor_mask[:, None]
            max_neighbors = neighbor_idx.shape[1]
            if max_neighbors == 0:
                return self_term[:, None] * forces
            neighbor_idx_masked = jnp.where(neighbor_mask, neighbor_idx, 0)
            idx_i = jnp.arange(N, dtype=jnp.int32)
            receivers = jnp.repeat(idx_i, max_neighbors)
            senders = neighbor_idx_masked.ravel()
            flat_mask = neighbor_mask.ravel()
            dense_rows = (N, max_neighbors)
        else:
            # Sparse / OrderedSparse: neighbor_idx shape (2, capacity)
            if neighbor_idx.ndim == 1:
                neighbor_idx = neighbor_idx[None, :]
            if neighbor_mask.ndim == 0:
                neighbor_mask = jnp.broadcast_to(neighbor_mask, neighbor_idx.shape[1:])
            capacity = neighbor_idx.shape[1]
            if capacity == 0:
                return self_term[:, None] * forces
            receivers = jnp.where(neighbor_mask, neighbor_idx[0], 0)
            senders = jnp.where(neighbor_mask, neighbor_idx[1], 0)
            flat_mask = neighbor_mask
            dense_rows = None

        # --- Shared accumulation (min-image kernel) ---
        delta_frac = _wrapped_frac_delta(positions_frac[senders] - positions_frac[receivers])
        rij = _to_real(delta_frac)
        r2 = jnp.sum(rij * rij, axis=-1)
        within_rcut = r2 < rcut2
        a_i = radii[receivers]
        a_j = radii[senders]
        if delta_cut is not None:
            pair_cut = a_i + a_j + jnp.asarray(delta_cut, dtype=dtype)
            within_rcut = within_rcut & (r2 < pair_cut * pair_cut)
        is_self_edge = receivers == senders
        mask_pairs = flat_mask & (~is_self_edge) & within_rcut

        velocities = self_term[:, None] * forces
        forces_senders = forces[senders]
        contrib_i = pair_contrib(
            rij, r2, mask_pairs, forces_senders, a_i, a_j)
        velocities = velocities + _sum_by_receiver(contrib_i, receivers, N, dense_rows)

        if include_ordered_backflow:
            forces_receivers = forces[receivers]
            contrib_j = pair_contrib(
                rij, r2, mask_pairs, forces_receivers, a_i, a_j)
            velocities = velocities + ops.segment_sum(contrib_j, senders, N)

        return velocities

    return core


def _resolve_apply_bookkeeping(
    *,
    state: RealSpaceState,
    positions: jnp.ndarray,
    displacement_fn: Callable,
    box_fn: Optional[Callable],
    fractional_coordinates: bool,
    rcut: float,
    lattice_extent: Optional[int],
    lattice_extra: float,
    box_jump_threshold: float,
    extra_capacity: int,
    neighbor_fn: Callable,
    core_lattice: Callable,
    core_min_image: Callable,
    neighbor: Optional[partition.NeighborList] = None,
    lattice_indices: Optional[jnp.ndarray] = None,
    zero_image_index: Optional[int] = None,
    box_matrix: Optional[jnp.ndarray] = None,
    **kwargs,
):
    """Resolve live-box, lattice, and neighbor-list state for an apply call."""
    dim = int(positions.shape[1])
    if box_matrix is None:
        box_matrix_local = current_box_matrix(
            displacement_fn, box_fn, dim, fractional_coordinates=fractional_coordinates, **kwargs)
    else:
        box_matrix_local = canonicalize_box_matrix(box_matrix, dim)
        if box_matrix_local is None:
            raise ValueError("box_matrix must be a scalar, vector, or matrix.")

    core_fn_selected = state.core_fn
    if core_fn_selected is None:
        raise ValueError("RealSpaceState is missing core_fn; reinitialize with build_Mr_apply().")
    using_lattice_kernel = core_fn_selected is core_lattice
    using_min_image_kernel = core_fn_selected is core_min_image

    if using_min_image_kernel and not isinstance(box_matrix_local, jax.core.Tracer):
        if not _is_min_image_safe(box_matrix_local, rcut=float(rcut)):
            raise ValueError(
                "Current box violates minimum-image safety (rcut > 0.5 * sigma_min(box)) "
                "for the selected real-space kernel. Rebuild in lattice mode."
            )

    if (using_lattice_kernel and lattice_extent is None and
            lattice_indices is None and isinstance(box_matrix_local, jax.core.Tracer)):
        raise ValueError(
            "Dynamic/traced box requires explicit lattice_extent (or lattice_indices) "
            "so the lattice-image set has static shape under jit."
        )
    force_rebuild_py = False
    if not (isinstance(box_matrix_local, jax.core.Tracer) or isinstance(state.box_matrix, jax.core.Tracer)):
        # Subtract in numpy: a jnp subtraction is staged out as a tracer when an
        # ambient trace is active (even for concrete operands), which would make
        # this host-side check fail inside jit for states whose box_matrix is a
        # concrete constant (e.g. the constrained Brownian stepper's mid-step re-apply).
        delta_box = (np.asarray(box_matrix_local, dtype=np.float64) -
                     np.asarray(state.box_matrix, dtype=np.float64))
        box_jump = float(np.linalg.norm(delta_box))
        force_rebuild_py = box_jump > float(box_jump_threshold)

    if lattice_indices is not None:
        lattice_indices_local = jnp.asarray(lattice_indices, dtype=jnp.int32)
        zero_idx = int(zero_image_index) if zero_image_index is not None else state.zero_image_index
    else:
        if force_rebuild_py and lattice_extent is None:
            lattice_indices_local, zero_idx = _compute_lattice_indices(
                box_matrix_local,
                rcut=float(rcut),
                lattice_extent=lattice_extent,
                lattice_extra=lattice_extra,
                warn_stacklevel=5,
            )
        else:
            lattice_indices_local = state.lattice_indices
            zero_idx = state.zero_image_index

    neighbor_kwargs = dict(kwargs)
    neighbor_box = _neighbor_box_from_matrix(box_matrix_local, fractional_coordinates)
    if neighbor_box is not None:
        neighbor_kwargs.setdefault("box", neighbor_box)
    else:
        neighbor_kwargs.pop("box", None)
    if neighbor is None:
        if state.neighbors is None:
            raise ValueError("RealSpaceState.neighbors is None; provide a neighbor list via 'neighbor'.")
        if force_rebuild_py:
            neighbors = neighbor_fn.allocate(positions, int(extra_capacity), **neighbor_kwargs) # type: ignore
        else:
            updated = state.neighbors.update(positions, **neighbor_kwargs)
            try:
                overflow_py = bool(np.asarray(updated.did_buffer_overflow))
                cell_small_py = bool(np.asarray(updated.cell_size_too_small))
                malformed_py = bool(np.asarray(updated.malformed_box))
            except (TypeError, jax_errors.TracerArrayConversionError, jax_errors.TracerBoolConversionError):
                neighbors = updated
            else:
                if overflow_py or cell_small_py or malformed_py:
                    neighbors = neighbor_fn.allocate(positions, int(extra_capacity), **neighbor_kwargs) # type: ignore
                else:
                    neighbors = updated
    else:
        neighbors = neighbor

    mask = partition.neighbor_list_mask(neighbors)
    return box_matrix_local, core_fn_selected, lattice_indices_local, zero_idx, neighbors, mask


def build_Mr_apply(
    space_fns,
    a,
    xi,
    eta,
    rcut,
    *,
    fractional_coordinates: bool = True,
    dr_threshold=None,
    capacity_multiplier=1.25,
    disable_cell_list=False,
    neighbor_format=partition.NeighborListFormat.Dense,
    extra_capacity=0,
    lattice_extent: Optional[int] = None,
    lattice_extra: float = 0.0,
    box_jump_threshold: Optional[float] = None,
    real_space_mode: RealSpaceMode = 'auto',
    delta_cut: Optional[float] = None,
):
    """Construct the neighbor-list-backed real-space mobility operator.

    Parameters
    ----------
    space_fns : tuple
        Typically the tuple returned by ``space.periodic_general`` or
        ``space.shearing``. Set ``fractional_coordinates`` to match the space.
    a, xi, eta : float
        Hydrodynamic parameters (sphere radius, splitting parameter, viscosity).
    rcut : float
        Real-space cutoff radius (in real units).
    fractional_coordinates : bool
        Whether the provided positions are fractional (default) or real. When
        using real coordinates, the physical box must be supplied (scalar/vector
        for orthogonal boxes or a matrix) so lattice sums can be constructed. For
        triclinic boxes, prefer fractional coordinates to keep neighbor lists consistent.
    dr_threshold, capacity_multiplier, disable_cell_list : float / bool
        Passed through to the JAX-MD neighbor-list builder.
    neighbor_format : partition.NeighborListFormat
        Neighbor list format to use. Dense yields the fastest path, while Sparse / OrderedSparse
        reduce memory usage for large systems.
    extra_capacity : int
        Additional neighbor list capacity used when allocating from initial
        positions.
    lattice_extent : Optional[int]
        Optional override for the symmetric lattice extent ``N`` producing integer
        shifts in [-N, N]^dim. If ``None`` (default) the extent is estimated from
        the instantaneous box via the smallest singular value and ``lattice_extra``.
    lattice_extra : float
        Non-negative padding added to the automatically estimated lattice extent.
        Ignored when ``lattice_extent`` is explicitly provided.
    box_jump_threshold : Optional[float]
        Outside JIT, force neighbor-list reallocation when the Frobenius norm
        of the box-matrix change exceeds this threshold. If None, defaults to
        ``dr_threshold``.
        In traced/JIT dynamic-box contexts with implicit ``lattice_extent``, strict
        Fiore mode raises an error rather than under-covering image sums.
    real_space_mode : {'auto', 'min_image', 'lattice'}
        Real-space evaluation kernel. ``lattice`` always uses the periodic-image
        lattice sum, ``min_image`` always uses a minimum-image-only kernel (valid
        only when ``rcut <= 0.5 * sigma_min(box)``), and ``auto`` selects the
        minimum-image kernel when this safety condition holds.

    Returns
    -------
    init_fn, apply_fn : Callable
        ``init_fn(positions, **kwargs) -> RealSpaceState`` allocates the
        neighbor list and lattice indices for the provided positions (fractional
        if ``fractional_coordinates`` is True, otherwise real).
        ``apply_fn(state, positions, forces, **kwargs)`` returns the real-space
        velocity together with the updated state.
    """

    if rcut <= 0.0:
        raise ValueError("rcut must be positive.")
    if delta_cut is not None and delta_cut <= 0.0:
        raise ValueError("delta_cut must be positive when provided.")
    if lattice_extra < 0.0:
        raise ValueError("lattice_extra must be non-negative.")
    if lattice_extent is not None and int(lattice_extent) < 0:
        raise ValueError("lattice_extent must be non-negative when provided.")

    # Set reasonable default for dr_threshold if not provided
    # Use 10% of rcut as a safe update threshold
    if dr_threshold is None:
        dr_threshold = 0.1 * rcut
    if box_jump_threshold is None:
        box_jump_threshold = float(dr_threshold)
    if box_jump_threshold < 0.0:
        raise ValueError("box_jump_threshold must be non-negative.")
    mode = _validate_real_space_mode(real_space_mode)

    if len(space_fns) < 2:
        raise ValueError("space_fns must contain at least displacement and shift functions.")
    displacement_fn, _ = space_fns[:2]
    box_fn = space_fns[2] if len(space_fns) > 2 else None

    # The neighbor list requires a box parameter at construction time. We don't
    # know the physical box yet (it will be threaded into `allocate`/`update`
    # via kwargs), so pass a neutral scalar placeholder (1.0). The real box is
    # provided later via `neighbor_kwargs.setdefault("box", ...)`.
    neighbor_fn = partition.neighbor_list(
        displacement_fn,
        box=1.0,
        r_cutoff=rcut,
        dr_threshold=dr_threshold,
        capacity_multiplier=capacity_multiplier,
        disable_cell_list=disable_cell_list,
        mask_self=False,
        fractional_coordinates=fractional_coordinates,
        format=neighbor_format,
    )

    rcut2 = float(rcut * rcut)
    core_lattice = _build_mr_core_lattice(
        xi, eta, rcut2, neighbor_format, fractional_coordinates, delta_cut)
    core_min_image = _build_mr_core_min_image(
        xi, eta, rcut2, neighbor_format, fractional_coordinates, delta_cut)

    def init_fn(positions, *, radii=None, extra_capacity_override=None, **kwargs):
        positions = jnp.asarray(positions)
        if radii is None:
            radii = jnp.full((positions.shape[0],), a, dtype=REAL_DTYPE)
        else:
            radii = jnp.asarray(radii, dtype=REAL_DTYPE)
            if radii.shape != (positions.shape[0],):
                raise ValueError(
                    f"radii must have shape ({positions.shape[0]},); got {radii.shape}.")
        dim = int(positions.shape[1])
        box_matrix = current_box_matrix(
            displacement_fn, box_fn, dim, fractional_coordinates=fractional_coordinates, **kwargs)
        core_fn_init, _ = _select_real_space_core(
            box_matrix,
            mode=mode,
            core_lattice=core_lattice,
            core_min_image=core_min_image,
            rcut=float(rcut),
        )
        lattice_indices, zero_idx = _compute_lattice_indices(
            box_matrix,
            rcut=float(rcut),
            lattice_extent=lattice_extent,
            lattice_extra=lattice_extra,
            warn_stacklevel=5,
        )
        cap_value = extra_capacity if extra_capacity_override is None else extra_capacity_override
        neighbor_kwargs = dict(kwargs)
        neighbor_box = _neighbor_box_from_matrix(box_matrix, fractional_coordinates)

        # For shear-capable boxes in fractional coordinates, optionally pre-allocate
        # the neighbor list at a bounded worst-case shear corner. This is a safety
        # heuristic for bounded remapped shear; when unsupported (e.g., box_fn
        # signature cannot accept per-plane gamma kwargs) we keep the current box.
        if box_fn is not None and fractional_coordinates and neighbor_box is not None:
            if (not _is_traced_value(neighbor_box) and
                    _box_fn_supports_shear_kwargs(box_fn, dim)):
                worst_np = _worst_case_shear_neighbor_box(
                    box_fn, dim, np.asarray(neighbor_box, dtype=np.float64))
                neighbor_box = jnp.asarray(worst_np, dtype=neighbor_box.dtype)
            neighbor_kwargs["box"] = neighbor_box  # always override for shearing
        elif neighbor_box is not None:
            neighbor_kwargs.setdefault("box", neighbor_box)
        else:
            neighbor_kwargs.pop("box", None)
        neighbors = neighbor_fn.allocate(positions, int(cap_value), **neighbor_kwargs) # type: ignore
        return RealSpaceState(
            neighbors=neighbors, # type: ignore
            lattice_indices=lattice_indices, # type: ignore
            zero_image_index=zero_idx, # type: ignore
            box_matrix=box_matrix, # type: ignore
            radii=radii, # type: ignore
            jacobi_diagonal=(1.0 / jnp.sqrt(
                polydisperse_real_self(radii, radii, xi, eta)))[:, None], # type: ignore
            fractional_coordinates=fractional_coordinates, # type: ignore
            core_fn=core_fn_init, # type: ignore
        )

    def apply_fn(state: RealSpaceState,
                 positions,
                 forces,
                 *,
                 neighbor: Optional[partition.NeighborList] = None,
                 lattice_indices: Optional[jnp.ndarray] = None,
                 zero_image_index: Optional[int] = None,
                 box_matrix: Optional[jnp.ndarray] = None,
                 **kwargs):
        positions = jnp.asarray(positions)
        forces = jnp.asarray(forces)

        if positions.shape != forces.shape:
            raise ValueError("positions and forces must have the same shape.")

        (box_matrix_local, core_fn_selected, lattice_indices_local, zero_idx,
         neighbors, mask) = _resolve_apply_bookkeeping(
            state=state,
            positions=positions,
            displacement_fn=displacement_fn,
            box_fn=box_fn,
            fractional_coordinates=fractional_coordinates,
            rcut=float(rcut),
            lattice_extent=lattice_extent,
            lattice_extra=lattice_extra,
            box_jump_threshold=float(box_jump_threshold),
            extra_capacity=extra_capacity,
            neighbor_fn=neighbor_fn,
            core_lattice=core_lattice,
            core_min_image=core_min_image,
            neighbor=neighbor,
            lattice_indices=lattice_indices,
            zero_image_index=zero_image_index,
            box_matrix=box_matrix,
            **kwargs,
        )

        # Forces are provided in real coordinates.
        forces_real = jnp.asarray(forces, dtype=REAL_DTYPE)

        # Apply core in real units
        velocities_real = core_fn_selected(
            positions,
            forces_real,
            neighbors.idx,
            mask,
            box_matrix_local,
            lattice_indices_local,
            zero_idx,
            state.radii,
        )

        next_state = RealSpaceState(
            neighbors=neighbors, # type: ignore
            lattice_indices=lattice_indices_local, # type: ignore
            zero_image_index=zero_idx, # type: ignore
            box_matrix=box_matrix_local, # type: ignore
            radii=state.radii, # type: ignore
            jacobi_diagonal=state.jacobi_diagonal, # type: ignore
            fractional_coordinates=fractional_coordinates, # type: ignore
            core_fn=core_fn_selected, # type: ignore
        )
        return velocities_real, next_state

    return init_fn, apply_fn


@jax.jit
def mr_matvec(state: RealSpaceState,
              positions: jnp.ndarray,
              vec: jnp.ndarray,
              *,
              neighbor: Optional[partition.NeighborList] = None) -> jnp.ndarray:
    """
    Apply the real-space mobility in real-coordinate basis.

    Forces are provided in real coordinates; the routine evaluates the
    real-space mobility using those inputs and returns the resulting real-space
    velocity.

    Parameters
    ----------
    state : RealSpaceState
        Real-space state returned by ``build_Mr_apply``.
    positions : (N,3) array
        Current particle positions (fractional if ``state.fractional_coordinates``
        is True, otherwise real).
    vec : (N,3) array
        Vector to which the mobility is applied (in real coordinates).
    neighbor : Optional[partition.NeighborList]
        Optional neighbor list to use instead of the one stored in ``state``.

    Returns
    -------
    (N,3) array
        Result of applying ``M^(r)`` to ``vec`` in real coordinates.
    """
    if state.core_fn is None:
        raise ValueError("RealSpaceState is missing core_fn; build_Mr_apply must be used.")

    positions = jnp.asarray(positions, dtype=REAL_DTYPE)
    vec = jnp.asarray(vec, dtype=REAL_DTYPE)
    neighbors = neighbor if neighbor is not None else state.neighbors
    if neighbors is None:
        raise ValueError("Real-space state is missing a neighbor list; provide one via the 'neighbor' argument.")
    mask = partition.neighbor_list_mask(neighbors)

    # Forces are provided in real coordinates.
    forces_real = jnp.asarray(vec, dtype=REAL_DTYPE)

    # Apply real-space mobility in real units
    v_real = state.core_fn(
        positions,
        forces_real,
        neighbors.idx,
        mask,
        state.box_matrix,
        state.lattice_indices,
        state.zero_image_index,
        state.radii,
    )

    return v_real
