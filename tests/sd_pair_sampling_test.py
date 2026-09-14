"""Covariance checks for analytic near-field Brownian pair sampling.

Run separately from rpy_* tests, which use a different precision configuration.
"""

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jax_md import partition, space  # noqa: E402
from jax_md.hydro import sd_brownian as sdb  # noqa: E402
from jax_md.hydro import sd_nearfield as nf  # noqa: E402
from jax_md.hydro import sd_nearfield_table as nf_table  # noqa: E402
from jax_md.hydro import sd_nearfield_stoch as nf_stoch  # noqa: E402

A = 1.0
ETA = 1.0


def _rel(actual, expected):
  actual = np.asarray(actual, dtype=np.float64)
  expected = np.asarray(expected, dtype=np.float64)
  return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-15)


def _hard_sphere_config(n, box_length, seed, min_gap):
  """Deterministic random-sequential-addition sphere configuration."""
  rng = np.random.default_rng(seed)
  points = []
  for _ in range(2_000_000):
    if len(points) == n:
      return np.asarray(points)
    candidate = rng.uniform(0.0, box_length, 3)
    if all(np.linalg.norm(
        (candidate - point)
        - box_length * np.round((candidate - point) / box_length))
           >= 2 * A + min_gap for point in points):
      points.append(candidate)
  raise RuntimeError(f'could not place {n} spheres in L={box_length}')


def test_nearfield_sqrt_production_accuracy():
  """The actual Gaussian-to-force map has covariance 2kT/dt R_nf.

  Different valid pair/global square roots need not give the same draw.
  Compare covariance factors deterministically, without Monte-Carlo error
  or a second approximate Lanczos oracle.
  """
  from types import SimpleNamespace

  n, box_length = 16, 10.0
  cart = _hard_sphere_config(n, box_length, seed=0, min_gap=0.05)
  positions = jnp.asarray(cart / box_length)
  key = jax.random.PRNGKey(5)
  kT, dt = 0.7, 0.03
  for fmt in (partition.NeighborListFormat.Dense,
              partition.NeighborListFormat.Sparse):
    init, apply = nf.build_nearfield_resistance(
        space.periodic_general(jnp.eye(3) * box_length), A, ETA,
        neighbor_format=fmt)
    state = SimpleNamespace(nf=init(positions))
    solver = SimpleNamespace(nf_apply=apply)
    assert not bool(state.nf.neighbors.did_buffer_overflow)
    prepared = apply.prepare(state.nf, positions)
    coeff = nf_stoch.pair_sqrt_coefficients(prepared.pair_fu_scalars)
    noise_shape = (prepared.pair_receivers.shape[0], 4, 3)

    def force_from_noise(z):
      return jnp.sqrt(2 * kT / dt) * nf_stoch.apply_pair_noise(
          prepared, coeff, z.reshape(noise_shape)).reshape(-1)

    factor = np.asarray(jax.jit(jax.jacrev(force_from_noise))(
        jnp.zeros(np.prod(noise_shape))))
    resistance = np.asarray(jax.vmap(lambda v: apply.apply_blocks_FU(
        prepared, v.reshape(n, 6)).reshape(-1))(jnp.eye(6 * n))).T
    assert _rel(factor @ factor.T, (2 * kT / dt) * resistance) < 1e-12

    sampler = sdb.make_nearfield_brownian_sampler(
        solver, state, positions, kT, dt, prepared=prepared,
        iters=1, tol=0.1)  # The analytic default is independent of these knobs.
    noise = jax.random.normal(key, noise_shape, dtype=positions.dtype)
    np.testing.assert_allclose(
        sampler(key).reshape(-1), force_from_noise(noise), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(sampler(key), sampler(key))

  # Empty pair buffers and all-isolated rows must remain exact zeros.
  for cart in (np.array([[1.0, 1.0, 1.0]]),
               np.array([[1.0, 1.0, 1.0], [6.0, 6.0, 6.0]])):
    positions = jnp.asarray(cart / box_length)
    state = SimpleNamespace(nf=init(positions))
    sampler = sdb.make_nearfield_brownian_sampler(
        solver, state, positions, kT, dt)
    np.testing.assert_array_equal(sampler(key), np.zeros((len(cart), 6)))


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_nearfield_pair_factor_covariance(dtype):
  """All table rows: near contact, cutoff, orientation, units, and PSD modes."""
  table = nf_table.load_resistance_table()
  # Float32 cannot resolve the deepest gaps. Sample only its supported range.
  keep = np.asarray(table.dist - 2) >= (1e-5 if dtype == jnp.float32 else 0)
  scalars = table.vals[keep].astype(dtype)
  rng = np.random.default_rng(91)
  directions = rng.normal(size=(len(scalars), 3))
  directions /= np.linalg.norm(directions, axis=1)[:, None]
  rhat = jnp.asarray(directions, dtype=dtype)
  a, eta = 1.7, 0.8
  dim = nf._dim_scalars(scalars, a, eta)
  fu = jnp.stack([dim[name] for name in nf_table.COLUMN_NAMES[:10]], -1)
  coeff = nf_stoch.pair_sqrt_coefficients(fu)
  factor = np.asarray(jax.jit(jax.vmap(jax.jacfwd(
      lambda n, c, z: nf_stoch.pair_force_from_noise(n, c, z.reshape(4, 3)),
      argnums=2)))(rhat, coeff, jnp.zeros((len(scalars), 12), dtype=dtype)),
      dtype=np.float64)
  si, ci = nf._build_pair_operators(rhat, scalars, a, eta)
  sj, cj = nf._build_pair_operators(-rhat, scalars, a, eta)
  expected = np.concatenate([
      np.concatenate([si[:, :6, :6], ci[:, :6, :6]], axis=-1),
      np.concatenate([cj[:, :6, :6], sj[:, :6, :6]], axis=-1)], axis=-2)
  covariance = factor @ factor.transpose(0, 2, 1)
  errors = np.linalg.norm(covariance - expected, axis=(1, 2))
  errors /= np.maximum(np.linalg.norm(expected, axis=(1, 2)), 1e-30)
  assert np.all(np.isfinite(factor))
  assert errors.max() < (2e-6 if dtype == jnp.float32 else 2e-14)
  np.testing.assert_array_equal(factor[-1], np.zeros((12, 12)))
