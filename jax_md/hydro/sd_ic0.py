"""Sparse IC(0): host symbolic/numeric setup, device sparse triangular solves.

No dense all-pairs matrix and no host callback inside a Krylov iteration.
Storage is linear in particle count for bounded close-neighbor degree. The
serial triangular sweep is portable JAX; vendor triangular kernels could be
faster on large GPUs. The host setup runs once per configuration.

A factor is the tuple ``(permutation, columns, entries, diagonal)`` of the
lower-triangular ``L`` with ``Q S~ Q^T ~ L L^T``: the RCM ordering ``Q`` as an
index array ``(6N,)``, the strictly-lower entries of each row padded to a
fixed width ``(6N, width)`` (padding is column 0 with entry 0), and the
diagonal of ``L`` ``(6N,)``.
"""
import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp


def _block_coordinates(block_rows, block_cols):
  """Scalar ``(rows, cols)`` of the ``6 x 6`` blocks at the given block indices."""
  offset = np.arange(6)
  rows = 6 * block_rows[:, None, None] + offset[None, :, None]
  cols = 6 * block_cols[:, None, None] + offset[None, None, :]
  shape = (block_rows.shape[0], 6, 6)
  return (np.broadcast_to(rows, shape).ravel(),
          np.broadcast_to(cols, shape).ravel())


def _drag_diagonal(zeta, n):
  """``(6n,)`` diagonal of the drag: ``zeta`` is a scalar or ``(6,)`` per particle."""
  return np.tile(np.broadcast_to(np.asarray(zeta, dtype=np.float64), (6,)), n)


def _assemble(diagonal, cross, receivers, senders, zeta):
  """``S~ = Z + R~^nf_FU`` as a scipy CSR matrix from close-pair blocks.

  ``Z = diag(zeta)`` with ``zeta`` a scalar or the ``(6,)`` rigid-body drag.
  """
  n = diagonal.shape[0]
  particles = np.arange(n)
  rows, cols, values = zip(
      _block_coordinates(particles, particles) + (diagonal.ravel(),),
      _block_coordinates(receivers, senders) + (cross.ravel(),),
      _block_coordinates(senders, receivers)
      + (cross.transpose(0, 2, 1).ravel(),))
  # Duplicate coordinates (zero padding slots, repeated pairs) are summed.
  matrix = sp.csr_matrix(
      (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
      shape=(6 * n, 6 * n))
  matrix = matrix + sp.diags(_drag_diagonal(zeta, n), format='csr')
  matrix.eliminate_zeros()
  return matrix


def _pack(factor, width, dtype):
  """Pad the strictly-lower rows of ``factor.L`` to ``width`` entries each."""
  lower = sp.tril(factor.L, k=-1, format='csr')
  counts = np.diff(lower.indptr)
  if np.max(counts, initial=0) > width:
    raise ValueError(
        'IC(0) sparse row capacity exceeded; increase ic0_max_neighbors')
  size = lower.shape[0]
  row = np.repeat(np.arange(size), counts)
  slot = np.arange(lower.nnz) - np.repeat(lower.indptr[:-1], counts)
  columns = np.zeros((size, width), dtype=np.int32)
  entries = np.zeros((size, width), dtype=dtype)
  columns[row, slot] = lower.indices
  entries[row, slot] = lower.data
  return (factor.perm.astype(np.int32), columns, entries,
          factor.L.diagonal().astype(dtype))


def prepare(blocks, *, zeta, max_neighbors=32):
  """Factor the drag plus the close-pair resistance in one host callback.

  ``blocks`` is the output of ``sd_nearfield.close_pair_blocks_FU``; ``zeta``
  is the drag added to the diagonal, a scalar or the ``(6,)`` rigid-body drag
  ``sd_preconditioners.SphereDrag.rigid`` (a host constant, not traced). The
  matrix is assembled, RCM-ordered and IC(0)-factored on the host
  (``sd_preconditioners_host.Ic0Preconditioner``); the factor comes back as
  fixed-shape device arrays for :func:`solve`. ``max_neighbors`` bounds the
  stored row width in particle blocks; a wider factor raises instead of
  dropping entries.

  The blocks are detached: a preconditioner affects convergence, not the
  derivative of the converged physical system, so the host factorization is
  never differentiated.
  """
  diagonal = blocks[0]
  n = diagonal.shape[0]
  dtype = diagonal.dtype
  width = min(6 * n, 6 * (max_neighbors + 1))

  def build(diagonal, cross, receivers, senders):
    from jax_md.hydro.sd_preconditioners_host import Ic0Preconditioner
    matrix = _assemble(np.asarray(diagonal), np.asarray(cross),
                       np.asarray(receivers), np.asarray(senders), zeta)
    return _pack(Ic0Preconditioner(matrix, zeta), width, dtype)

  shape = (jax.ShapeDtypeStruct((6 * n,), jnp.int32),
           jax.ShapeDtypeStruct((6 * n, width), jnp.int32),
           jax.ShapeDtypeStruct((6 * n, width), dtype),
           jax.ShapeDtypeStruct((6 * n,), dtype))
  inputs = jax.tree.map(jax.lax.stop_gradient, tuple(blocks))
  return jax.pure_callback(build, shape, *inputs, vmap_method='sequential')


def _triangular_solve(factor, rhs):
  """Apply ``Q^T L^-T L^-1 Q`` by one forward and one backward sweep."""
  permutation, columns, entries, diagonal = factor
  n = diagonal.shape[0]
  b = rhs.reshape(-1)[permutation]

  def forward(i, x):
    value = (b[i] - jnp.sum(entries[i] * x[columns[i]])) / diagonal[i]
    return x.at[i].set(value)
  x = jax.lax.fori_loop(0, n, forward, jnp.zeros_like(b))

  def backward(k, x):
    i = n - 1 - k
    value = x[i] / diagonal[i]
    x = x.at[i].set(value)
    return x.at[columns[i]].add(-entries[i] * value)
  x = jax.lax.fori_loop(0, n, backward, x)
  return jnp.zeros_like(b).at[permutation].set(
      x, unique_indices=True).reshape(rhs.shape)


def solve(factor, rhs):
  """Apply the symmetric factor inverse, with an explicit transpose solve."""
  permutation, columns, entries, diagonal = factor

  def matvec(x):
    v = x.reshape(-1)[permutation]
    lt_v = (diagonal * v).at[columns.reshape(-1)].add(
        (entries * v[:, None]).reshape(-1))
    result = diagonal * lt_v + jnp.sum(entries * lt_v[columns], axis=1)
    return jnp.zeros_like(v).at[permutation].set(
        result, unique_indices=True).reshape(x.shape)

  return jax.lax.custom_linear_solve(
      matvec, rhs, solve=lambda _, b: _triangular_solve(factor, b),
      symmetric=True)
