"""Validation for discrete-species polydisperse UF RPY mobility."""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jax_md import partition, simulate, space
from jax_md.hydro import rpy, rpy_real, rpy_wave
from jax_md.hydro.rpy_wave_det_helpers import _stencil_1d
from jax_md.hydro.rpy_real_det_helpers import (
    polydisperse_real_fg,
    polydisperse_real_self,
    free_space_polydisperse_fg,
    rpy_master_s,
    rpy_master_s1,
    rpy_master_s2,
    rpy_master_s3,
)


def _dtype():
  return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


@pytest.mark.parametrize('support', [1, 2, 7, 8, 9])
def test_stencil_selects_nearest_periodic_nodes(support):
  grid = 32
  # Include both sides of half-node transitions and periodic boundaries.
  coordinates = jnp.asarray(
      [-0.1, 0.0, 0.1, 0.49, 0.51, 0.9, 31.49, 31.51, 31.9, 32.1],
      dtype=_dtype()) / grid
  indices, offsets = jax.jit(jax.vmap(
      lambda t: _stencil_1d(t, grid, support)))(coordinates)
  distances = (np.asarray(coordinates)[:, None]
               - np.arange(grid)[None, :] / grid + 0.5) % 1.0 - 0.5
  nearest = np.argsort(np.abs(distances), axis=1)[:, :support]
  # Either node is valid when distances tie at the edge of the support.
  np.testing.assert_allclose(
      np.sort(np.abs(np.take_along_axis(distances, indices, axis=1)), axis=1),
      np.sort(np.abs(np.take_along_axis(distances, nearest, axis=1)), axis=1),
      atol=1e-7)
  np.testing.assert_allclose(
      offsets, np.take_along_axis(distances, indices, axis=1), atol=1e-7)


@pytest.mark.parametrize('support', [8, 9])
@pytest.mark.parametrize('polydisperse', [False, True])
def test_wave_accuracy_under_subgrid_translations(support, polydisperse):
  grid, length, xi, eta = 32, 12.0, 0.7, 1.3
  rng = np.random.default_rng(23)
  positions = rng.uniform(size=(8, 3))
  forces = rng.normal(size=(8, 3))
  forces -= forces.mean(axis=0)
  labels = np.arange(8) % 2
  radii = np.where(labels == 1, 1.5, 1.0) if polydisperse else np.ones(8)

  # Independent Fourier sum over exactly the FFT modes, without a window.
  axis = np.fft.fftfreq(grid, 1 / grid)
  q = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
  q = q[np.any(q != 0, axis=1)]
  k = 2 * np.pi * q / length
  k2 = np.sum(k * k, axis=1)
  shape = (np.exp(2j * np.pi * (q @ positions.T))
           * np.sinc(np.sqrt(k2)[:, None] * radii[None, :] / np.pi))
  force_q = shape.conj() @ forces
  projected = force_q - k * np.sum(k * force_q, axis=1)[:, None] / k2[:, None]
  z = k2 / (4 * xi * xi)
  weight = (1 + z) * np.exp(-z) / (eta * length**3 * k2)
  reference = np.real(shape.T @ (weight[:, None] * projected))

  state = rpy_wave.build_Mw_state(
      jnp.eye(3, dtype=_dtype()) * length, 1.0, xi, eta,
      grid, grid, grid, support,
      species=jnp.asarray(labels) if polydisperse else None,
      species_radii=jnp.asarray([1.0, 1.5], dtype=_dtype())
      if polydisperse else None)
  apply = jax.jit(rpy_wave.build_Mw_apply(state))
  for shift in [0.0, 0.25, 0.5, 0.75, 1.0]:
    translated = (positions + shift * np.asarray([1.0, -1.0, 0.7]) / grid) % 1
    velocity = apply(jnp.asarray(translated, dtype=_dtype()),
                     jnp.asarray(forces, dtype=_dtype()))
    relative_error = np.linalg.norm(velocity - reference) / np.linalg.norm(reference)
    assert relative_error < 5e-5, (shift, relative_error)


@pytest.mark.skipif(not jax.config.jax_enable_x64,
                    reason='reference values require float64')
def test_master_function_reference_and_parity():
  values = np.asarray([
      rpy_master_s(1.0), rpy_master_s1(1.0),
      rpy_master_s2(1.0), rpy_master_s3(1.0)], dtype=np.float64)
  expected = np.asarray([
      0.0448690069256, 0.0140121139332,
      -0.0394698247222, 0.084072683599], dtype=np.float64)
  np.testing.assert_allclose(values, expected, rtol=2e-11, atol=2e-13)
  x = jnp.asarray([0.25, 1.0, 2.5], dtype=_dtype())
  np.testing.assert_allclose(rpy_master_s(-x), -rpy_master_s(x), atol=2e-14)
  np.testing.assert_allclose(rpy_master_s1(-x), rpy_master_s1(x), atol=2e-14)
  np.testing.assert_allclose(rpy_master_s2(-x), -rpy_master_s2(x), atol=2e-14)
  np.testing.assert_allclose(rpy_master_s3(-x), rpy_master_s3(x), atol=2e-14)


@pytest.mark.skipif(not jax.config.jax_enable_x64,
                    reason='reference values require float64')
def test_polydisperse_real_kernel_reference_rows_and_self():
  rows = [
      (1.0, 1.0, 0.5, 3.0, -1.54822978878e-3, 1.13006241945e-3),
      (1.0, 1.75, 0.5, 2.0, 1.30372773907e-3, 2.17247046977e-3),
      (1.0, 1.75, 0.5, 0.5, 2.04946639756e-3, 1.78826023807e-3),
      (0.4, 2.2, 1.1, 1.7, 1.43605457912e-4, -2.80400299981e-4),
      (1.0, 3.0, 0.8, 1.0, -2.61172212932e-4, -2.27186893095e-4),
  ]
  for a, b, xi, distance, expected_f, expected_g in rows:
    f, g = polydisperse_real_fg(distance, a, b, xi, 1.0)
    np.testing.assert_allclose(
        [f, g], [expected_f, expected_g], rtol=2e-10, atol=2e-13)
    f_swap, g_swap = polydisperse_real_fg(distance, b, a, xi, 1.0)
    np.testing.assert_allclose([f, g], [f_swap, g_swap], atol=2e-14)

  np.testing.assert_allclose(
      polydisperse_real_self(1.0, 1.75, 0.6, 1.0),
      2.06990755523e-4, rtol=2e-10)

  for boundary in (0.75, 2.75):
    left = free_space_polydisperse_fg(boundary - 1e-8, 1.0, 1.75, 1.0)
    right = free_space_polydisperse_fg(boundary + 1e-8, 1.0, 1.75, 1.0)
    np.testing.assert_allclose(left, right, rtol=2e-7, atol=2e-10)
  inside = free_space_polydisperse_fg(0.2, 1.0, 1.75, 1.0)
  expected_inside = 1.0 / (6.0 * np.pi * 1.75)
  np.testing.assert_allclose(inside, [expected_inside, expected_inside])


def _build_poly(species):
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  positions = jnp.asarray([
      [0.15, 0.20, 0.25],
      [0.40, 0.22, 0.27],
      [0.68, 0.63, 0.58],
  ], dtype=_dtype())
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  init_fn, apply_fn = rpy.build_rpy_mobility(
      space_fns,
      xi=0.7,
      eta=1.0,
      a=jnp.asarray([1.0, 1.5], dtype=_dtype()),
      delta_cut=2.5,
      P=4,
      Mgrid=8,
      include_brownian=True,
      lattice_extent=1,
  )
  state = init_fn(
      positions,
      species=jnp.asarray(species, dtype=jnp.int32),
  )
  return positions, state, apply_fn


@pytest.mark.parametrize('factory', [rpy_wave.build_wave_modes,
                                    rpy_wave.build_Mw_state,
                                    rpy_wave.build_Mw])
@pytest.mark.parametrize('table', [[1.2], [0.8, 1.5]])
def test_wave_builders_allow_species_without_scalar_radius(factory, table):
  labels = jnp.asarray([0, len(table) - 1], dtype=jnp.int32)
  kwargs = dict(xi=0.7, eta=1.0, Mx=8, My=8, Mz=8, P_support=4,
                species=labels, species_radii=jnp.asarray(table, dtype=_dtype()))
  box = jnp.eye(3, dtype=_dtype()) * 12
  inferred = factory(box, **kwargs)
  explicit = factory(box, a=table[0], **kwargs)
  if factory is rpy_wave.build_Mw:
    inferred = inferred[0]()
    explicit = explicit[0]()
  positions = jnp.asarray([[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], dtype=_dtype())
  forces = jnp.asarray([[1.0, 0.2, 0.0], [-1.0, -0.2, 0.0]], dtype=_dtype())
  key = jax.random.PRNGKey(31)
  for state in (inferred, explicit):
    assert state.params.a == pytest.approx(table[0])
  tolerance = 2e-12 if jax.config.jax_enable_x64 else 2e-6
  np.testing.assert_allclose(
      jax.jit(rpy_wave.build_Mw_apply(inferred))(positions, forces),
      rpy_wave.mw_matvec(explicit, positions, forces),
      rtol=tolerance, atol=tolerance)
  for actual, expected in zip(
      jax.jit(rpy_wave.build_Mw_apply_and_sample(inferred))(key, positions, forces),
      rpy_wave.build_Mw_apply_and_sample(explicit)(key, positions, forces)):
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_wave_builder_still_requires_monodisperse_radius_and_grid_parameters():
  box = jnp.eye(3, dtype=_dtype()) * 12
  with pytest.raises(ValueError, match='a is required'):
    rpy_wave.build_Mw_state(box, xi=0.7, eta=1.0, Mx=8, My=8, Mz=8, P_support=4)
  with pytest.raises(TypeError, match='Missing required wave parameters: xi'):
    rpy_wave.build_Mw_state(box, a=1.0, eta=1.0, Mx=8, My=8, Mz=8, P_support=4)


@pytest.mark.parametrize('species,radii', [
    (None, [1.0, 1.5]), ([0, 1], None),
    ([0, 2], [1.0, 1.5]), ([-1, 0], [1.0, 1.5]),
    ([0.0, 1.0], [1.0, 1.5]), ([0.0, 0.5], [1.0, 1.5]),
    ([False, True], [1.0, 1.5]), ([[0, 1]], [1.0, 1.5]),
    ([0], []), ([0], 1.0), ([0], [[1.0]]),
    ([0], [0.0]), ([0], [-1.0]), ([0], [np.nan]),
    ([0], [np.inf]), ([0], [1.0 + 1j]), ([0], ['1.0']),
    (np.asarray([2**32], dtype=np.uint64), [1.0]),
])
def test_wave_builder_rejects_invalid_species_metadata(species, radii):
  with pytest.raises(ValueError, match='species'):
    rpy_wave.build_Mw_state(
        jnp.eye(3, dtype=_dtype()) * 12, 1.0, 0.7, 1.0, 8, 8, 8, 4,
        species=species, species_radii=radii,
        attach_sqrt=True, attach_fused=True)


@pytest.mark.parametrize('polydisperse', [False, True])
def test_wave_factories_bind_species_and_allow_jitted_overrides(polydisperse):
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  positions = jnp.asarray([[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], dtype=_dtype())
  forces = jnp.asarray([[1.0, 0.2, 0.0], [-1.0, -0.2, 0.0]], dtype=_dtype())
  labels = jnp.asarray([0, 1], dtype=jnp.int32)
  radii = jnp.asarray([1.0, 1.5], dtype=_dtype())
  state = rpy_wave.build_Mw_state(
      box, 1.0, 0.7, 1.0, 8, 8, 8, 4,
      species=labels if polydisperse else None,
      species_radii=radii if polydisperse else None,
      attach_sqrt=True, attach_fused=True)
  key = jax.random.PRNGKey(31)
  tolerance = 2e-12 if jax.config.jax_enable_x64 else 2e-6
  sampler = rpy_wave.build_Mw_sqrt_sampler(state)
  fused = rpy_wave.build_Mw_apply_and_sample(state)

  expected_velocity = rpy_wave.mw_matvec(state, positions, forces)
  expected_noise = state.sqrt_fn(
      key, positions, species=state.species, species_radii=state.species_radii)
  velocities = [state.apply_fn(positions, forces),
                rpy_wave.build_Mw_apply(state)(positions, forces)]
  noises = [state.sqrt_fn(key, positions), sampler(key, positions)]
  for fn in (state.fused_fn, fused):
    velocity, noise = fn(key, positions, forces)
    velocities.append(velocity)
    noises.append(noise)
  for velocity in velocities:
    np.testing.assert_allclose(
        velocity, expected_velocity, rtol=tolerance, atol=tolerance)
  for noise in noises:
    np.testing.assert_allclose(
        noise, expected_noise, rtol=tolerance, atol=tolerance)

  # A reused cached kernel must accept live labels and radii under JIT.
  new_labels = labels[::-1]
  new_radii = jnp.asarray([0.8, 1.8], dtype=_dtype())
  reused = state.set(species=new_labels, species_radii=new_radii)
  expected_velocity = rpy_wave.mw_matvec(reused, positions, forces)
  expected_noise = rpy_wave.build_Mw_sqrt_sampler(reused)(key, positions)
  np.testing.assert_allclose(
      rpy_wave.build_Mw_apply(reused)(positions, forces), expected_velocity,
      rtol=tolerance, atol=tolerance)

  @jax.jit
  def override(species, species_radii):
    kwargs = dict(species=species, species_radii=species_radii)
    return (state.apply_fn(positions, forces, **kwargs),
            sampler(key, positions, **kwargs),
            fused(key, positions, forces, **kwargs))

  velocity, noise, (fused_velocity, fused_noise) = override(new_labels, new_radii)
  for actual in (velocity, fused_velocity):
    np.testing.assert_allclose(
        actual, expected_velocity, rtol=tolerance, atol=tolerance)
  for actual in (noise, fused_noise):
    np.testing.assert_allclose(
        actual, expected_noise, rtol=tolerance, atol=tolerance)


def test_polydisperse_full_operator_is_symmetric_and_finite():
  positions, state, apply_fn = _build_poly([0, 1, 0])
  ndof = positions.size
  dense = np.zeros((ndof, ndof), dtype=np.float64)
  for col in range(ndof):
    force = np.zeros((positions.shape[0], 3), dtype=np.float64)
    force.reshape(-1)[col] = 1.0
    velocity, _ = apply_fn(state, positions, jnp.asarray(force, dtype=_dtype()))
    dense[:, col] = np.asarray(velocity).reshape(-1)
  tolerance = 2e-10 if jax.config.jax_enable_x64 else 3e-5
  np.testing.assert_allclose(dense, dense.T, rtol=tolerance, atol=tolerance)
  assert np.all(np.isfinite(dense))
  assert np.linalg.eigvalsh(0.5 * (dense + dense.T)).min() > -10.0 * tolerance


def test_single_species_table_matches_monodisperse_delta_cutoff():
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  positions = jnp.asarray(
      [[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], dtype=_dtype())
  force = jnp.asarray([[1.0, 0.2, 0.0], [-1.0, -0.2, 0.0]], dtype=_dtype())
  common = dict(xi=0.7, eta=1.0, delta_cut=2.0, P=4, Mgrid=8,
                include_brownian=False, lattice_extent=1)
  mono_init, mono_apply = rpy.build_rpy_mobility(
      space_fns, a=1.0, **common)
  species_init, species_apply = rpy.build_rpy_mobility(
      space_fns, a=[1.0], **common)
  mono_state = mono_init(positions)
  species_state = species_init(positions)
  mono_velocity, _ = mono_apply(mono_state, positions, force)
  species_velocity, _ = species_apply(species_state, positions, force)
  tolerance = 2e-12 if jax.config.jax_enable_x64 else 2e-6
  np.testing.assert_allclose(
      mono_velocity, species_velocity, rtol=tolerance, atol=tolerance)


def test_polydisperse_builder_validation_and_estimator_cutoff():
  box = jnp.eye(3, dtype=_dtype()) * 10.0
  estimate = rpy.estimate_rpy_params(
      1e-4, box, N=20, phi=0.1,
      a=[1.0, 1.8], species_counts=[10, 10],
      xi_override=0.5)
  assert estimate.delta_cut is not None
  np.testing.assert_allclose(
      estimate.rcut, 2.0 * 1.8 + estimate.delta_cut, rtol=1e-12)
  mono_min = rpy.estimate_rpy_params(
      1e-4, box, a=1.0, N=20, phi=0.1, xi_override=0.5)
  np.testing.assert_allclose(estimate.kcut, mono_min.kcut, rtol=1e-12)

  weighted_ref = ((3.0 * 1.0 ** 3 + 1.0 * 2.0 ** 3) / 4.0) ** (1.0 / 3.0)
  weighted = rpy.estimate_rpy_params(
      1e-4, box, N=4, phi=0.0,
      a=[1.0, 2.0], species_counts=[3, 1])
  np.testing.assert_allclose(weighted.xi, 0.5 / weighted_ref, rtol=1e-12)
  legacy = rpy.estimate_rpy_params(
      1e-4, box, a=1.25, N=4, phi=0.0)
  np.testing.assert_allclose(legacy.xi, 0.5 / 1.25, rtol=1e-12)
  with pytest.raises(ValueError, match='sum to N'):
    rpy.estimate_rpy_params(
        1e-4, box, N=4, phi=0.1,
        a=[1.0, 2.0], species_counts=[1, 1])

  space_fns = space.periodic_general(box, fractional_coordinates=True)
  init_fn, _ = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], xi=0.7, eta=1.0,
      delta_cut=2.0, P=4, Mgrid=8,
      include_brownian=False, lattice_extent=1)
  positions = jnp.zeros((3, 3), dtype=_dtype())
  with pytest.raises(ValueError, match='only one of radii and species'):
    init_fn(positions, radii=jnp.asarray([1.0, 1.5, 1.0]),
            species=jnp.asarray([0, 1, 0]))
  with pytest.raises(ValueError, match='lie in'):
    init_fn(positions, species=jnp.asarray([0, 2, 0]))
  # An unused species entry is wasteful, not invalid: warn and keep going.
  with pytest.warns(UserWarning, match=r'entries \[1\] have no particles'):
    unused_state = init_fn(positions, species=jnp.zeros((3,), dtype=jnp.int32))
  assert unused_state.wave.species_radii.shape == (2,)
  with pytest.raises(ValueError, match='only for the UF mobility'):
    rpy.build_rpy_mobility(
        space_fns, a=[1.0, 1.5], xi=0.7, eta=1.0,
        delta_cut=2.0, P=4, Mgrid=8,
        use_stresslet=True)


def test_radii_are_classified_against_the_declared_table():
  """Per-particle radii must land on the declared table, round-off included."""
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  positions = jnp.asarray([
      [0.15, 0.20, 0.25], [0.40, 0.22, 0.27], [0.68, 0.63, 0.58]
  ], dtype=_dtype())
  force = jnp.asarray([
      [1.0, 0.2, -0.1], [-0.7, 0.3, 0.2], [-0.3, -0.5, -0.1]
  ], dtype=_dtype())
  init_fn, apply_fn = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], xi=0.7, eta=1.0, delta_cut=2.5,
      P=4, Mgrid=8, include_brownian=False, lattice_extent=1)

  by_label = init_fn(positions, species=jnp.asarray([0, 1, 0], jnp.int32))
  # Radii perturbed at the 1e-12 level must classify to the same species.
  perturbed = jnp.asarray([1.0, 1.5 * (1.0 + 1e-12), 1.0 - 1e-12],
                          dtype=_dtype())
  by_radii = init_fn(positions, radii=perturbed)
  np.testing.assert_array_equal(
      np.asarray(by_label.wave.species), np.asarray(by_radii.wave.species))
  velocity_label, _ = apply_fn(by_label, positions, force)
  velocity_radii, _ = apply_fn(by_radii, positions, force)
  np.testing.assert_array_equal(
      np.asarray(velocity_label), np.asarray(velocity_radii))

  # A radius that is genuinely off-table is an error, not a silent snap.
  with pytest.raises(ValueError, match='matches no entry'):
    init_fn(positions, radii=jnp.asarray([1.0, 1.2, 1.0], dtype=_dtype()))
  with pytest.raises(ValueError, match=r'shape \(3,\)'):
    init_fn(positions, radii=jnp.asarray([1.0, 1.5], dtype=_dtype()))
  # Neither radii nor labels is an error naming both options.
  with pytest.raises(ValueError, match='radii=|species='):
    init_fn(positions)


def test_duplicate_table_entries_are_rejected():
  """Round-off duplicates must not become two species."""
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  for table in ([1.0, 1.0], [1.0, 1.0 + 1e-13, 1.5]):
    with pytest.raises(ValueError, match='same radius to within'):
      rpy.build_rpy_mobility(space_fns, a=table, xi=0.7, eta=1.0,
                             delta_cut=2.0, P=4, Mgrid=8)
    with pytest.raises(ValueError, match='same radius to within'):
      rpy.estimate_rpy_params(1e-4, box, table, 10, 0.1)
  # A scalar and a length-one table are both accepted.
  rpy.build_rpy_mobility(space_fns, a=1.0, xi=0.7, eta=1.0, P=4, Mgrid=8)
  rpy.build_rpy_mobility(space_fns, a=[1.0], xi=0.7, eta=1.0, P=4, Mgrid=8)

  # The duplicate guard uses the same tolerance as radius matching, so a table
  # can never hold two entries that matching could not tell apart.
  near = [1.0, 1.0005]
  build = lambda **kw: rpy.build_rpy_mobility(
      space_fns, a=near, xi=0.7, eta=1.0, delta_cut=2.0, P=4, Mgrid=8,
      include_brownian=False, lattice_extent=1, **kw)
  build()  # distinct at the default 1e-6
  with pytest.raises(ValueError, match='same radius to within'):
    build(species_rtol=1e-3)
  with pytest.raises(ValueError, match='same radius to within'):
    rpy.estimate_rpy_params(1e-4, box, near, 10, 0.1, species_rtol=1e-3)

  # Widening species_rtol widens matching in step with the guard.
  positions = jnp.zeros((3, 3), dtype=_dtype())
  off_table = jnp.asarray([1.0, 1.0002, 1.0], dtype=_dtype())
  strict_init, _ = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], xi=0.7, eta=1.0, delta_cut=2.0, P=4, Mgrid=8,
      include_brownian=False, lattice_extent=1)
  with pytest.raises(ValueError, match='matches no entry'):
    strict_init(positions, radii=off_table)
  loose_init, _ = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], xi=0.7, eta=1.0, delta_cut=2.0, P=4, Mgrid=8,
      include_brownian=False, lattice_extent=1, species_rtol=1e-3)
  with pytest.warns(UserWarning, match='have no particles'):
    loose_state = loose_init(positions, radii=off_table)
  np.testing.assert_array_equal(
      np.asarray(loose_state.wave.species), [0, 0, 0])


def test_species_from_radii_collapses_round_off_duplicates():
  radii = np.asarray([1.0, 1.5, 1.0 + 2e-13, 1.5 - 1e-13, 1.0])
  table, species = rpy.species_from_radii(radii)
  assert table.shape == (2,)
  np.testing.assert_allclose(table, [1.0, 1.5], rtol=1e-11)
  np.testing.assert_array_equal(species, [0, 1, 0, 1, 0])
  np.testing.assert_allclose(table[species], radii, rtol=1e-11)
  # The derived table round-trips through the builder and back to labels.
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  init_fn, _ = rpy.build_rpy_mobility(
      space_fns, a=table, xi=0.7, eta=1.0, delta_cut=2.0, P=4, Mgrid=8,
      include_brownian=False, lattice_extent=1)
  positions = jnp.zeros((5, 3), dtype=_dtype())
  state = init_fn(positions, radii=jnp.asarray(radii, dtype=_dtype()))
  np.testing.assert_array_equal(np.asarray(state.wave.species), species)
  # A near-continuous distribution is a warning, not a silent 1000-FFT build.
  with pytest.warns(UserWarning, match='binned onto a coarser table'):
    rpy.species_from_radii(np.linspace(1.0, 2.0, 32))


@pytest.mark.parametrize('case', ['chain', 'repeated_endpoint', 'boundary'])
@pytest.mark.filterwarnings('ignore:species_from_radii found:UserWarning')
def test_species_from_radii_bounds_error_and_round_trips(case):
  rtol = rpy.SPECIES_RTOL
  if case == 'chain':
    radii = 1.0 + np.arange(9) * 0.9e-6
  elif case == 'repeated_endpoint':
    radii = np.asarray([1.0] + [1.0 + 2e-6] * 8)
  else:
    # The nearest absolute radius can be outside its relative tolerance even
    # though the larger representative accepts the input at the boundary.
    rtol = 2.0 ** -10
    radii = np.asarray([1.0 - 2.0 * rtol + rtol ** 2, 1.0 - rtol, 1.0])
  radii = radii[np.random.default_rng(12).permutation(radii.size)]
  table, species = rpy.species_from_radii(radii, rtol=rtol)
  assert table.size > 1
  assert np.all(np.abs(radii - table[species]) / table[species] <= rtol)
  assert np.all(np.diff(table) / table[1:] > rtol)

  box = jnp.eye(3, dtype=_dtype()) * 12.0
  init_fn, _ = rpy.build_rpy_mobility(
      space.periodic_general(box, fractional_coordinates=True),
      a=table, xi=0.7, eta=1.0, species_rtol=rtol,
      delta_cut=2.0, P=4, Mgrid=8, include_brownian=False, lattice_extent=1)
  positions = jnp.zeros((radii.size, 3), dtype=_dtype())
  by_radius = init_fn(positions, radii=radii)
  by_label = init_fn(positions, species=species)
  np.testing.assert_array_equal(np.asarray(by_radius.wave.species), species)
  np.testing.assert_array_equal(by_radius.real.radii, by_label.real.radii)


def test_cutoff_semantics_and_estimator_round_trip():
  """rcut and delta_cut mean the same thing for a scalar and for a table."""
  box = jnp.eye(3, dtype=_dtype()) * 24.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  positions = jnp.asarray([[0.2, 0.2, 0.2], [0.35, 0.2, 0.2]], dtype=_dtype())
  force = jnp.asarray([[1.0, 0.2, 0.0], [-1.0, -0.2, 0.0]], dtype=_dtype())

  # delta_cut and the equivalent absolute rcut agree when no pair is filtered.
  common = dict(xi=0.7, eta=1.0, P=4, Mgrid=8, include_brownian=False,
                lattice_extent=0, real_space_mode='min_image')
  gap_init, gap_apply = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], delta_cut=2.0, **common)
  abs_init, abs_apply = rpy.build_rpy_mobility(
      space_fns, a=[1.0, 1.5], rcut=2.0 * 1.5 + 2.0, **common)
  # Both particles take the largest radius so that the per-pair gap filter
  # a_i + a_j + delta_cut coincides with the global 2*max(a) + delta_cut.
  # Species 0 is then unpopulated, which warns by design.
  labels = jnp.asarray([1, 1], dtype=jnp.int32)
  gap_velocity, _ = gap_apply(gap_init(positions, species=labels),
                              positions, force)
  abs_velocity, _ = abs_apply(abs_init(positions, species=labels),
                              positions, force)
  np.testing.assert_allclose(gap_velocity, abs_velocity, rtol=1e-6, atol=1e-9)

  with pytest.raises(ValueError, match='only one of rcut and delta_cut'):
    rpy.build_rpy_mobility(space_fns, a=1.0, rcut=4.0, delta_cut=2.0, **common)
  with pytest.raises(ValueError, match='largest pair diameter'):
    rpy.build_rpy_mobility(space_fns, a=[1.0, 1.5], rcut=2.9, **common)

  # The estimate round-trips into the builder for both scalar and table.
  for radius in (1.0, [1.0, 1.5]):
    estimate = rpy.estimate_rpy_params(1e-3, box, radius, 20, 0.1)
    kwargs = estimate.as_builder_kwargs()
    assert kwargs['rcut'] == pytest.approx(estimate.rcut)
    init_fn, apply_fn = rpy.build_rpy_mobility(
        space_fns, a=radius, eta=1.0, include_brownian=False, **kwargs)
    state = init_fn(positions, **({} if np.isscalar(radius)
                                  else {'species': labels}))
    velocity, _ = apply_fn(state, positions, force)
    assert np.all(np.isfinite(velocity))
  # A table always reports the surface gap it solved for; a scalar does not.
  assert rpy.estimate_rpy_params(1e-3, box, 1.0, 20, 0.1).delta_cut is None
  table_estimate = rpy.estimate_rpy_params(1e-3, box, [1.0, 1.5], 20, 0.1)
  np.testing.assert_allclose(
      table_estimate.rcut, 2.0 * 1.5 + table_estimate.delta_cut, rtol=1e-12)


def test_real_space_pair_gap_cutoff_filters_by_pair_radius():
  box = jnp.eye(3, dtype=_dtype()) * 20.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  init_fn, apply_fn = rpy_real.build_Mr_apply(
      space_fns, 1.0, 0.7, 1.0, 4.5, delta_cut=0.5,
      fractional_coordinates=True, lattice_extent=0,
      real_space_mode='min_image')
  positions = jnp.asarray([[0.2, 0.2, 0.2], [0.35, 0.2, 0.2]], dtype=_dtype())
  force = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=_dtype())

  small_state = init_fn(positions, radii=jnp.asarray([1.0, 1.0], dtype=_dtype()))
  small_velocity, _ = apply_fn(small_state, positions, force)
  np.testing.assert_allclose(small_velocity[0], 0.0, atol=1e-12)

  mixed_state = init_fn(positions, radii=jnp.asarray([1.0, 2.0], dtype=_dtype()))
  mixed_velocity, _ = apply_fn(mixed_state, positions, force)
  assert float(jnp.linalg.norm(mixed_velocity[0])) > 1e-8


@pytest.mark.parametrize('radii', [[1.0], [1.0, 1.0, 1.0], [0.5, 1.5, 0.5]],
                         ids=['single', 'monodisperse', 'polydisperse'])
@pytest.mark.parametrize('delta_cut', [None, 1.5], ids=['absolute', 'gap'])
def test_ordered_sparse_real_space_includes_self_images(radii, delta_cut):
  radii = np.asarray(radii)
  box = jnp.asarray([[4.0, 1.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
                    dtype=_dtype())
  positions = jnp.asarray([[0.15, 0.20, 0.10], [0.60, 0.35, 0.40],
                           [0.25, 0.70, 0.80]][:radii.size], dtype=_dtype())
  forces = jnp.asarray(np.random.default_rng(41).normal(size=positions.shape),
                       dtype=_dtype())
  rcut = 8.0 if delta_cut is None else 2.0 * radii.max() + delta_cut
  outputs = []
  for fmt in (partition.Dense, partition.Sparse, partition.OrderedSparse):
    init_fn, apply_fn = rpy_real.build_Mr_apply(
        space.periodic_general(box, fractional_coordinates=True),
        radii[0], 0.5, 1.0, rcut, delta_cut=delta_cut,
        neighbor_format=fmt, lattice_extent=2, real_space_mode='lattice')
    state = init_fn(positions, radii=radii)
    if fmt is partition.OrderedSparse and radii.size == 1:
      assert state.neighbors.idx.shape[1] == 0
    velocity, _ = jax.jit(apply_fn)(state, positions, forces)
    outputs.append(np.asarray(velocity))

  atol = 2e-12 if jax.config.jax_enable_x64 else 2e-7
  for velocity in outputs[1:]:
    np.testing.assert_allclose(velocity, outputs[0], rtol=2e-5, atol=atol)

  if radii.size == 1:
    # Independent diagonal reference using the legacy monodisperse pair
    # tensor: the isolated self term plus each admitted nonzero image once.
    isolated = float(rpy_real.Mr_self(1.0, 0.5)) / (6.0 * np.pi) * np.asarray(forces)
    expected = isolated.copy()
    for index in np.ndindex(5, 5, 5):
      shift = np.asarray(index) - 2
      image = np.asarray(box) @ shift
      if np.any(shift) and np.dot(image, image) < rcut ** 2:
        block = np.asarray(rpy_real.Mr_pair_block(jnp.asarray(image), 1.0, 0.5, 1.0))
        expected[0] += block @ np.asarray(forces[0])
    np.testing.assert_allclose(outputs[-1], expected, rtol=2e-5, atol=atol)
    if delta_cut is None:
      assert np.linalg.norm(expected - isolated) > 1e-5


@pytest.mark.parametrize('grid', [dict(Mx=16, My=8, Mz=8),
                                dict(Mgrid=8, My=16), dict(Mgrid=8, Mz=16)])
@pytest.mark.parametrize('theta', [None, 0.1])
def test_non_cubic_fft_grids_are_rejected(grid, theta):
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  for a, extra in ((1.0, {}), ([1.0, 1.5], {}),
                   (1.0, dict(use_stresslet=True))):
    with pytest.raises(ValueError, match='cubic FFT grid'):
      rpy.build_rpy_mobility(
          space_fns, a=a, xi=0.7, eta=1.0, P=4, theta=theta, **grid, **extra)
  dims = [grid.get(axis, grid.get('Mgrid')) for axis in ('Mx', 'My', 'Mz')]
  with pytest.raises(ValueError, match='cubic FFT grid'):
    rpy_wave.build_Mw_state(box, 1.0, 0.7, 1.0, *dims, 4, theta=theta)


@pytest.mark.parametrize('polydisperse', [False, True])
def test_cubic_fft_grid_accepts_non_cubic_physical_box(polydisperse):
  box = jnp.asarray([[14.0, 1.5, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 10.0]],
                    dtype=_dtype())
  positions = jnp.asarray([[0.2, 0.3, 0.4], [0.6, 0.5, 0.7]], dtype=_dtype())
  forces = jnp.asarray([[1.0, 0.2, 0.0], [-1.0, -0.2, 0.0]], dtype=_dtype())
  init_fn, apply_fn = rpy.build_rpy_mobility(
      space.periodic_general(box, fractional_coordinates=True),
      a=[1.0, 1.5] if polydisperse else 1.0, xi=0.7, eta=1.0,
      Mx=8, My=8, Mz=8, P=4, rcut=4.0, include_brownian=False)
  state = init_fn(positions, **(dict(species=[0, 1]) if polydisperse else {}))
  velocity, _ = jax.jit(apply_fn)(state, positions, forces)
  assert np.all(np.isfinite(np.asarray(velocity)))
  np.testing.assert_allclose(state.wave.params.A, box)


def test_polydisperse_brownian_path_is_finite():
  positions, state, apply_fn = _build_poly([0, 1, 0])
  force = jnp.zeros_like(positions)
  velocity, noise, _, info = apply_fn(
      state, positions, force, brownian_key=jax.random.PRNGKey(17),
      kT=1.0, dt=1e-3, mr_iters=8)
  assert jnp.all(jnp.isfinite(velocity))
  assert jnp.all(jnp.isfinite(noise))
  assert int(info['real_solver_iters']) <= 8


@pytest.mark.skipif(not jax.config.jax_enable_x64,
                    reason='statistical covariance reference uses float64')
def test_polydisperse_brownian_covariance_matches_mobility():
  positions, state, apply_fn = _build_poly([0, 1, 0])
  ndof = positions.size
  dense = np.zeros((ndof, ndof), dtype=np.float64)
  for col in range(ndof):
    force = np.zeros(positions.shape, dtype=np.float64)
    force.reshape(-1)[col] = 1.0
    velocity, _ = apply_fn(state, positions, jnp.asarray(force, dtype=_dtype()))
    dense[:, col] = np.asarray(velocity).reshape(-1)

  keys = jax.random.split(jax.random.PRNGKey(9), 1024)
  samples = jax.vmap(
      lambda key: rpy.brownian_increment(
          key, state, positions, kT=1.0, dt=0.5, mr_iters=10))(keys)
  samples = np.asarray(samples).reshape((keys.shape[0], ndof))
  covariance = samples.T @ samples / samples.shape[0]
  relative_error = np.linalg.norm(covariance - dense) / np.linalg.norm(dense)
  assert relative_error < 0.16


@pytest.mark.skipif(not jax.config.jax_enable_x64,
                    reason='xi-invariance reference uses float64')
def test_polydisperse_total_mobility_is_xi_independent():
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)
  positions = jnp.asarray([
      [0.15, 0.20, 0.25], [0.40, 0.22, 0.27], [0.68, 0.63, 0.58]
  ], dtype=_dtype())
  species = jnp.asarray([0, 1, 0], dtype=jnp.int32)
  force = jnp.asarray([
      [1.0, 0.2, -0.1], [-0.7, 0.3, 0.2], [-0.3, -0.5, -0.1]
  ], dtype=_dtype())
  outputs = []
  for xi in (0.5, 0.9):
    init_fn, apply_fn = rpy.build_rpy_mobility(
        space_fns, a=[1.0, 1.5], xi=xi, eta=1.0,
        delta_cut=5.0, P=8, Mgrid=24,
        include_brownian=False, lattice_extent=1)
    with pytest.warns(UserWarning, match='exceeds half'):
      state = init_fn(positions, species=species)
    velocity, _ = apply_fn(state, positions, force)
    outputs.append(np.asarray(velocity))
  relative_error = (np.linalg.norm(outputs[0] - outputs[1]) /
                    np.linalg.norm(outputs[0]))
  assert relative_error < 5e-5


def test_polydisperse_simulator_initializes_and_steps():
  box = jnp.eye(3, dtype=_dtype()) * 12.0
  space_fns = space.periodic_general(box, fractional_coordinates=True)

  def force_fn(positions, **kwargs):
    del kwargs
    return jnp.zeros_like(positions)

  init_fn, step_fn = simulate.rpy(
      space_fns, force_fn, dt=1e-3, kT=1.0,
      a=[1.0, 1.5], xi=0.7, eta=1.0,
      delta_cut=2.0, P=4, Mgrid=8, lattice_extent=1, mr_iters=4)
  positions = jnp.asarray([[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], dtype=_dtype())
  state = init_fn(
      jax.random.PRNGKey(0), positions,
      species=jnp.asarray([0, 1], dtype=jnp.int32))
  next_state = step_fn(state)
  assert jnp.all(jnp.isfinite(next_state.integrator_position))
