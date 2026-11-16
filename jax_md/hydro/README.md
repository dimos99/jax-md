# JAX-MD Hydrodynamics Module

This module provides hydrodynamic mobility operators for Stokes flow simulations of colloidal suspensions in periodic domains.

## Overview

The hydrodynamic interactions between particles suspended in a viscous fluid are computed using a split-Ewald RPY method, which decomposes the mobility operator into:

```
M = M^(r) + M^(w)
```

where:
- **M^(r)**: Real-space contribution (short-range, computed with closed-form kernels)
- **M^(w)**: Wave-space contribution (long-range, computed using Spectral Ewald with FFTs)

## Three levels of hydrodynamics

The package offers three levels of accuracy. Pick the cheapest one that captures
the physics you need — each level costs more than the one above it.

| Level | What it resolves | Entry point |
|---|---|---|
| **RPY mobility** | Far-field hydrodynamic coupling only. Fastest. | `rpy.build_rpy_mobility()`, `simulate.rpy` |
| **Stresslet-constrained RPY** | Adds rigidity (E = 0): particles resist local strain. | `build_rpy_mobility(..., use_stresslet=True, constrained=True)`, `simulate.constrained_rpy` |
| **Full Stokesian Dynamics** | Adds near-field lubrication, so near-contact pairs are resolved. Most accurate, most expensive. | `hydro.build_saddle_solve()`, `simulate.sd` |

The RPY levels are documented below. For full SD, see
**[`STOKESIAN_DYNAMICS.md`](STOKESIAN_DYNAMICS.md)** — a self-contained
walkthrough of the method, the code map, the sign conventions, and the tuning
knobs, written for someone who does not already know Stokesian Dynamics. For a
beginner-oriented derivation and error analysis of the default thermal-drift
method, see **[`IMPLICIT_THERMAL_DRIFT.md`](IMPLICIT_THERMAL_DRIFT.md)**.
For current solver choices, their shared interface, and convergence reporting,
see **[`PRECONDITIONERS.md`](PRECONDITIONERS.md)**.

## Modules

Public API is re-exported from `jax_md.hydro`; the implementation modules are
listed so you know where to look when modifying.

**Far-field RPY mobility**

| Module | Role |
|---|---|
| `rpy.py` | Public builder `build_rpy_mobility()` + `estimate_rpy_params()`; combines M^(r) and M^(w) |
| `rpy_real.py` | Re-export shim for the real-space modules below |
| `rpy_real_det.py` | Deterministic M^(r), force-only |
| `rpy_real_det_dipole.py` | Deterministic M^(r), grand (force + couplet) |
| `rpy_real_stoch.py` | Lanczos sampler for M^(r)^{1/2} |
| `rpy_real_det_helpers.py`, `rpy_real_det_dipole_helpers.py`, `rpy_real_lattice_helpers.py` | Scalar kernels, lattice-image bookkeeping |
| `rpy_wave.py` | Re-export shim for the wave-space modules below |
| `rpy_wave_det.py` | Deterministic M^(w), force-only (Spectral Ewald) |
| `rpy_wave_det_dipole.py` | Deterministic M^(w), grand (force + couplet) |
| `rpy_wave_stoch.py` | Fourier-space sampler for M^(w)^{1/2} |
| `rpy_wave_det_helpers.py` | NUFFT spread/gather, mode builders |
| `rpy_moments.py` | **Single source of truth** for couplet / stresslet / torque conventions |

**Stresslet constraint**

| Module | Role |
|---|---|
| `rpy_constrained.py` | Solves `E = 0` for the stresslet: `R_FU^{-1} = M_UF − M_US M_ES^{-1} M_EF` |
| `rpy_brownian_constrained.py` | Constrained Brownian midpoint SDAE integrator |

**Full Stokesian Dynamics** (see [`STOKESIAN_DYNAMICS.md`](STOKESIAN_DYNAMICS.md))

| Module | Role |
|---|---|
| `sd_nearfield_table.py` | Loads/interpolates the 22 tabulated lubrication scalars |
| `sd_nearfield.py` | Matrix-free near-field resistance `R^nf` |
| `sd_saddle.py` | Deterministic saddle-point solve `R_FU = Bᵀ M⁻¹ B + R^nf_FU` |
| `sd_preconditioners.py` | Shared preconditioner factory and solver capabilities; see [PRECONDITIONERS.md](PRECONDITIONERS.md) |
| `sd_preconditioners_host.py` | Host reference resistance assembly, RCM ordering, and IC(0) factorization |
| `sd_ic0.py` | Hybrid sparse IC(0): host setup and device triangular solves |
| `sd_inner_cg.py` | Residual-checked inner CG for the adaptive `cg` preconditioner |
| `sd_fgmres.py` | Flexible right-preconditioned GMRES with iteration/failure counters |
| `sd_krylov.py` | Saddle solve entry point: FGMRES with implicit derivatives |
| `sd_solver_diagnostics.py` | Shared residual-based convergence/status contract |
| `sd_brownian.py` | Brownian SD step: split noise + implicit tangent drift (RFD fallback) |

### Key functions in the RPY modules

#### `rpy.py` - Main Interface
High-level function for building complete RPY mobility operators:
- `build_rpy_mobility()`: Accepts JAX-MD space functions (works with static and shearing boxes)

#### `rpy_real.py` - Real-Space Mobility
Implements M^(r) with dimensional transverse/longitudinal pair coefficients:
- `build_Mr_apply()`: Returns `(init_fn, apply_fn)` that manage neighbor lists automatically
- `F1F2_closed_form()`: Viscosity-independent geometric coefficients F1(r; a, ξ) and F2(r; a, ξ) from Fiore Appendix A
- `Mr_self()`: Eta-independent self-mobility factor; multiply by 1/(6πηa) for Cartesian self-mobility
- `polydisperse_real_fg()`: Exact branch-free unequal-radius UF kernel generated from the spherical-shell master function
- `species_from_radii()`: Group per-particle radii into a discrete species table, collapsing round-off duplicates

#### `rpy_wave.py` - Wave-Space Mobility  
Implements M^(w) using Spectral Ewald:
- `build_wave_modes()`: Precomputes shape (P), fluid kernels (B), and metadata, returning a `WaveSpaceState` for M^(w)
- `build_Mw_apply()`: Constructs the wave-space mobility operator from a `WaveSpaceState`
- `build_B_modes()`: Fluid kernel only (for advanced/custom pipelines)
- NUFFT operations: `spread()`, `gather()` for particle-grid transfers
- Deterministic implementation: `rpy_wave_det.py` (Fiore Ch. 3, Eq. 3.16–3.19)
- Stochastic utilities: `rpy_wave_stoch.py` (square-root sampling / fused apply+sample)

## Quick Start

```python
import jax
from jax_md import space
from jax_md.hydro import rpy
import jax.numpy as jnp

# Define periodic box
box = jnp.eye(3) * 10.0  # 10x10x10 cubic box
space_fns = space.periodic_general(box, fractional_coordinates=True)

# Build mobility operator (init/apply pair)
init_fn, apply_fn = rpy.build_rpy_mobility(
    space_fns,
    a=0.03,      # particle radius
    xi=0.7,      # Ewald splitting parameter (xi * a ≈ 0.5 is a good starting point)
    eta=1.0,     # fluid viscosity
    P=16,        # quadrature points
    Mgrid=64     # FFT grid size
)

# Apply to compute velocities (positions in fractional coords)
positions = jnp.array([[0.1, 0.2, 0.3], [0.5, 0.6, 0.7]])  # fractional coords
forces = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
state = init_fn(positions)
velocities, state = apply_fn(state, positions, forces)

# With Brownian noise
key = jax.random.PRNGKey(0)
velocities, noise, state, info = apply_fn(
    state,
    positions,
    forces,
    brownian_key=key,
    kT=1.0,
    dt=1e-3,
)
```

`xi` must be positive; values with `xi * a ≈ 0.5` are a good starting point.

FFT grids currently require `Mx == My == Mz`; use `Mgrid` to set all three.
Unequal FFT dimensions raise an error because the Gaussian window does not
yet support them accurately. Rectangular and sheared physical boxes remain
supported with a cubic FFT grid.

### Discrete polydisperse UF mobility

The force-to-translation and Brownian paths accept a table of exact radii in
place of the scalar `a`. Each particle's own radius then goes to `init_fn`,
which classifies it against the declared table:

```python
init_fn, apply_fn = rpy.build_rpy_mobility(
    space_fns,
    a=jnp.array([1.0, 1.5]),   # scalar for monodisperse, table for polydisperse
    xi=0.7,
    eta=1.0,
    delta_cut=3.0,             # surface-to-surface real-space cutoff
    P=12,
    Mgrid=48,
)

state = init_fn(positions, radii=jnp.array([1.0, 1.5, 1.0]))
velocities, state = apply_fn(state, positions, forces)
```

Integer labels into the table work too — `init_fn(positions, species=...)` —
but radii are usually what you already have, and classifying them is safer
than maintaining a parallel label array.

The low-level wave builders (`build_wave_modes`, `build_Mw_state`, and
`build_Mw`) also accept species metadata without a redundant scalar `a`:

```python
wave_state = rpy_wave.build_Mw_state(
    box, xi=0.7, eta=1.0, Mx=32, My=32, Mz=32, P_support=8,
    species=labels, species_radii=jnp.array([1.0, 1.5]))
```

For monodisperse calls, `a` remains required. Existing positional calls
continue to work. Import the low-level module with
`from jax_md.hydro import rpy_wave`.

If you need to build the table from data, `rpy.species_from_radii(radii)`
returns `(table, labels)`, collapsing radii that differ only by round-off
onto one species. That guard runs on the table as well: two entries within a
relative `1e-6` of each other are rejected rather than silently costing two
sets of FFTs. Use `species_rtol=` on the builder to widen the matching
tolerance.

**Cost.** The table length is the number of wave-space FFT sets, and the
wave-space work grows roughly linearly in it — measured at `N=4000`,
`Mgrid=48`, `P=8`: 32 ms monodisperse, 69 ms for 2 species, 113 ms for 4,
303 ms for 8. Treat 2–4 species as the practical ceiling and bin a continuous
size distribution onto a coarse table. Radius tables are UF-only: stresslets,
constraints, rotation, lubrication and Stokesian Dynamics remain
monodisperse.

**Cutoffs.** `delta_cut` is a surface gap and means the same thing for a
scalar radius and for a table: the neighbor list uses the global radius
`2*max(a) + delta_cut` and each pair is additionally filtered at
`a_i + a_j + delta_cut`. `rcut` is the absolute centre-to-centre alternative,
also valid in both modes, with no per-pair filtering. They are mutually
exclusive. A table defaults to gap semantics, because one absolute cutoff is
a different number of surface gaps for each size ratio.

For automatic tuning, pass the same table to the estimator. It uses the
minimum radius for the wave-error bound, the maximum for the global cutoff,
and the population-weighted cubic mean for the xi heuristic:

```python
params = rpy.estimate_rpy_params(
    1e-4, box, jnp.array([1.0, 1.5]), N, phi,
    species_counts=jnp.array([800, 200]),
)

init_fn, apply_fn = rpy.build_rpy_mobility(
    space_fns, a=jnp.array([1.0, 1.5]), eta=1.0,
    **params.as_builder_kwargs())
```

`as_builder_kwargs()` emits `xi`, `rcut`, `P`, `Mx/My/Mz`, `theta` and
`lattice_extent`, so an estimate reaches the builder (or the `simulate` RPY
integrators) without transcribing fields by hand. `params.delta_cut` is the
surface gap the estimator solved for; it is `None` for a scalar radius, where
Fiore's bound is an absolute cutoff with no surface-gap counterpart.

Existing monodisperse calls continue to use a scalar `a=...` unchanged.
For remapped shear, pass `shear_remap=True`, `shear_vector_schedule=...`,
and `shear_planes=("xy",)` to the estimator for simple xy shear. Declare
every plane that can become nonzero, including during oscillatory motion.
The estimator bounds each declared strain over [-0.5, 0.5]; it does not
infer activity by sampling the schedule. Omitting `shear_planes` with a
remapped schedule conservatively enables all supported planes and may
increase interpolation support. Without a schedule, the undeformed bound
is used. An empty tuple explicitly declares no active planes.

Validate the real-space kernel in float64; cancellation makes very small
unequal-particle separations less accurate in float32.

## Worked examples

Runnable end-to-end scripts, in rough order of increasing complexity:

| Path | What it shows |
|---|---|
| [`notebooks/constrained_rpy_shear_tutorial.ipynb`](../../notebooks/constrained_rpy_shear_tutorial.ipynb) | Guided walkthrough: build a mobility, run constrained Brownian dynamics under shear |
| [`examples/shear/shear_constrained_rpy.py`](../../examples/shear/shear_constrained_rpy.py) | Constrained-RPY NEMD driver with a Lees-Edwards shear schedule |
| [`examples/shear/shear_rpy.py`](../../examples/shear/shear_rpy.py) | Plain RPY under shear |

## Shearing Flows

For non-equilibrium molecular dynamics (NEMD) with simple shear:

```python
from jax_md import space
from jax_md.hydro import rpy

# Define shearing box
gamma_dot = 0.1  # shear rate
shear_fn = lambda t: gamma_dot * t
space_fns = space.shearing(box, shear_schedule=shear_fn, fractional_coordinates=True)

# Build mobility operator (same pattern)
init_fn, apply_fn = rpy.build_rpy_mobility(space_fns, a=0.03, xi=0.7, eta=1.0, P=16, Mgrid=64)

# Use with time-dependent box (pass kwargs through)
state = init_fn(positions, t=0.0)
velocities, state = apply_fn(state, positions, forces, t=current_time)
```

## Stresslet-Constrained Mobility (Fiore & Swan 2018)

Rigid spheres cannot deform with the local fluid strain. Enforcing this
*stresslet constraint* extends the RPY mobility to the **grand mobility**, which
couples particle forces **F** and couplets **C** to velocities **U** and
velocity gradients **D** (Fiore & Swan 2018, Eqs. 30–31):

```
[U; D] = M · [F; C],   M = M^(w) + M^(r)
```

Decomposing the couplet into its symmetric stresslet **S** and antisymmetric
torque **L**, and the gradient into rate of strain **E** and angular velocity
**Ω**, the rigid constraint **E = 0** is solved for the stresslet (Eq. 36),
giving the stresslet-constrained mobility (Eqs. 37–38):

```
R_FU^{-1} = M_UF − M_US · M_ES^{-1} · M_EF
```

`M_ES` is symmetric positive-definite and well conditioned, so the stresslet is
recovered matrix-free with GMRES (~8–10 iterations, independent of `N`).

```python
from jax_md import space
from jax_md.hydro import rpy

space_fns = space.periodic_general(box, fractional_coordinates=True)

# Grand mobility: forces + couplets -> velocities + velocity gradients.
init_fn, apply_fn = rpy.build_rpy_mobility(
    space_fns, a=0.03, xi=0.7, eta=1.0, P=16, Mgrid=64, use_stresslet=True)
state = init_fn(positions)
(velocities, gradients), state = apply_fn(state, positions, forces, couplets=C)

# Stresslet-constrained mobility (the stresslet is solved for, not supplied).
init_fn, apply_fn = rpy.build_rpy_mobility(
    space_fns, a=0.03, xi=0.7, eta=1.0, P=16, Mgrid=64,
    use_stresslet=True, constrained=True)
state = init_fn(positions)
(velocities, stresslets), state = apply_fn(state, positions, forces)
```

### Constrained Brownian dynamics

Adding the stresslet constraint turns the equations of motion into an index-1
stochastic differential-algebraic equation (SDAE). It is integrated with the
Fiore & Swan midpoint scheme, which produces Brownian displacements consistent
with the fluctuation-dissipation theorem for the constrained system *without*
forming the square root of the constrained operator: the unconstrained slip is
drawn by positive split sampling (real-space Lanczos square root + wave-space
analytic square root), and the midpoint correlation reproduces the thermal
drift `kT ∇·R_FU^{-1}` to O(dt).

```python
brownian_init, step = apply_fn.make_brownian_step(kT=1.0, dt=1e-3)
state = brownian_init(positions, jax.random.PRNGKey(0))
state, info = step(state)   # advance one constrained Brownian step
```

### Full simulations (recommended entry point)

For writing simulation *scripts* — a chosen pair potential, time stepping, and
shear — use the JAX-MD-conventional integrators in `simulate.py`, which wrap the
stepper above and add the Lees-Edwards shear schedule + fractional remap so the
strain (and the neighbor-list cell size) stay bounded over long runs:

```python
from jax_md import energy, simulate, space

displacement, shift, box_of = space.shearing(
    box, shear_schedule=lambda t: gamma_dot * t,
    fractional_coordinates=True, remap=True)
energy_fn = energy.soft_sphere_pair(displacement, sigma=0.6, epsilon=2.0)

init_fn, apply_fn = simulate.constrained_rpy_with_shear(
    (displacement, shift, box_of), energy_fn, dt=1e-3, kT=1.0,
    a=0.15, eta=1.0,
    shear_vector_schedule=lambda t: (gamma_dot * t, 0.0 * t, 0.0 * t),
    tol=1e-3, n_particles=positions.shape[0])

state = init_fn(jax.random.PRNGKey(0), positions)
apply_fn = jax.jit(apply_fn)
for _ in range(n_steps):
    state = apply_fn(state)
# Per-particle hydrodynamic stresslets: state.brownian_state.stresslet  (N, 5)
```

`xi` and the grid (`rcut`/`P`/`Mgrid`/`theta`/`lattice_extent`) are left unset
here, so the integrator sizes them from `tol` via
[`estimate_rpy_params`](#stresslet-constrained-mobility-fiore--swan-2018) (pass
`n_particles`/`phi` for the cost-optimal `xi`). Supply any of them explicitly to
pin it; pass `xi=...` to fix the splitting and have only the unset grid
parameters estimated.

Use `simulate.constrained_rpy` (with `space.periodic_general`) for the free,
unsheared case. Worked end-to-end examples:
[`examples/shear/shear_constrained_rpy.py`](../../examples/shear/shear_constrained_rpy.py)
and the notebook
[`notebooks/constrained_rpy_shear_tutorial.ipynb`](../../notebooks/constrained_rpy_shear_tutorial.ipynb).

## Full Stokesian Dynamics (Fiore & Swan 2019)

The RPY mobility is a *far-field* approximation: it misses the lubrication
forces that diverge as two spheres approach contact. Full Stokesian Dynamics
adds the short-ranged near-field resistance `R^nf` back in, giving the FSD
resistance

```
R_FU = Bᵀ M⁻¹ B + R^nf_FU
```

where `M` is the same grand mobility used above, `B` embeds the rigid degrees of
freedom `(U, Ω)` into moment space, and `R^nf` is a pairwise-additive lubrication
correction that is nonzero only below `r_lub = 4a`. Because `M⁻¹` is never
formed, this is solved as a symmetric **indefinite** saddle-point system with
GMRES:

```
A = [[M, B], [Bᵀ, −R^nf_FU]]
```

Use this level when particles come close enough for lubrication to matter —
dense suspensions, gelation, contact-rich rheology.

Near-field Brownian forces use analytic equal-sphere pair factors by default
(`nf_method='pair'`), preserving the lubrication covariance up to roundoff
without a Lanczos stopping tolerance. The older approximate sampler remains
available as `nf_method='lanczos'`; only that option uses `nf_iters`.
The new factorization changes seeded trajectories while preserving their
target distribution. Far-field sampling is unchanged.

```python
from jax_md import energy, simulate, space

displacement, shift = space.periodic_general(box, fractional_coordinates=True)
energy_fn = energy.soft_sphere_pair(displacement, sigma=2 * a, epsilon=100.0)

init_fn, apply_fn = simulate.sd(
    (displacement, shift), energy_fn, dt=1e-4, kT=1.0,
    a=1.0, eta=1.0,
    tol=1e-3, n_particles=positions.shape[0])

state = init_fn(jax.random.PRNGKey(0), positions)
for _ in range(n_steps):
    state = apply_fn(state)
# Per-particle hydrodynamic stresslets: state.stresslet  (N, 5) orthonormal
```

`simulate.sd_with_shear` is the Lees-Edwards counterpart, taking the same
`shear_vector_schedule` as `constrained_rpy_with_shear`. Ewald parameters are
estimated from `tol` exactly as in the constrained case.

Note the contrast with the constrained-RPY example above: the SD timestep is
already jitted end-to-end internally, so **do not** wrap `apply_fn` in an outer
`jax.jit`. Neighbor lists are refreshed with shape-preserving updates to keep
that compilation reusable across steps.

The lower-level deterministic solve is available directly as
`hydro.build_saddle_solve(...) -> (init_fn, solve_fn)` when you want resistance
solves without an integrator.

**Read [`STOKESIAN_DYNAMICS.md`](STOKESIAN_DYNAMICS.md) before modifying any
`sd_*` module.** It documents the three coordinate spaces, the sign conventions
that differ from the reference FSD C++/CUDA code, the preconditioner options,
the validation tests, and the tuning knobs (`JAX_MD_SD_MIN_GAP`, GMRES
tolerances, neighbor-list capacity).

## Implementation Details

### Coordinate Systems
- **Fractional coordinates** (default): Positions in [0,1)³, compatible with arbitrary triclinic boxes
- **Real coordinates**: Physical positions in box units (used internally in real-space)

### Deterministic wave-space
The deterministic wave-space operator follows Fiore Ch. 3 (Eq. 3.16–3.19):
`M^(w) = D† · P† · B · P · D`, accelerated via NUFFT quadrature and Spectral Ewald
deconvolution. See `rpy_wave_det.py` for the canonical implementation.

### Error Control
The method has three independent error sources:
1. **Real-space truncation** (ε_R): exponentially decaying with cutoff radius
2. **Wave-space truncation** (ε_W): exponentially decaying with FFT grid size
3. **Quadrature error** (ε_q): exponentially decaying with stencil support P

### Performance Notes
- Wave-space: O(N P³ + M³ log M) with FFTs
- Real-space: O(N) with automated neighbor lists (rebuilds triggered by dr_threshold)
- For small systems: real-space dominates; for large systems: FFT dominates

## References

1. Fiore, A. M., et al. "Rapid sampling of stochastic displacements in Brownian dynamics simulations." *J. Chem. Phys.* 146, 124116 (2017). — PSE method.
2. Fiore, A. M., & Swan, J. W. "Rapid sampling of stochastic displacements in Brownian dynamics simulations with stresslet constraints." *J. Chem. Phys.* 148, 044114 (2018). — Grand mobility, stresslet constraint, constrained Brownian dynamics.
3. Fiore, A. M., & Swan, J. W. "Fast Stokesian dynamics." *J. Fluid Mech.* 878 (2019): 544-597. — Near-field lubrication, saddle-point solve, Brownian SD.
4. Wang, M., & Brady, J. F. "Spectral Ewald acceleration of Stokesian dynamics." *J. Comput. Phys.* 306 (2016): 443-477.
5. Lindbo, D., & Tornberg, A. K. "Spectral accuracy in fast Ewald-based methods." *J. Comput. Phys.* 230 (2011): 8744-8761.
6. Jeffrey, D. J., & Onishi, Y. "Calculation of the resistance and mobility functions for two unequal rigid spheres in low-Reynolds-number flow." *J. Fluid Mech.* 139 (1984): 261-290. — Near-field resistance scalars.
7. Townsend, A. K. *Phys. Fluids* 35 (2023): 127126. — Corrected near-field Jeffrey-Onishi expressions; the near-contact source for `data/resistance_table.npz`.
8. Wilson, H. J. *J. Comput. Phys.* 245 (2013): 302-316. — Lamb/reflection method; the midfield source for the same table.

## Testing

The test suite lives under `tests/`. Fast (`not slow`) coverage:
- `tests/rpy_test.py` — core mobility: analytic RPY limits (self + pair),
  two-particle tensor symmetry, split consistency (`M = M^(r) + M^(w)`) and
  xi-invariance, symmetry / PSD / translational / Galilean invariance,
  lightweight fluctuation-dissipation covariance, and parameter validation.
- `tests/rpy_stresslet_test.py` — grand mobility / couplet conventions,
  rotlet-pinned moment signs, post-NUFFT traceless checks.
- `tests/rpy_constrained_test.py` — stresslet-constrained mobility:
  zero-strain residual, `M_ES` symmetry/PSD, dense Schur-complement agreement,
  short-time self-diffusivity pinned to Fiore & Swan (2018) Fig. 7.
- `tests/rpy_brownian_constrained_test.py` — positive-split covariance,
  midpoint vs Euler-Maruyama equilibrium (Boltzmann / structure-factor) checks.
- `tests/rpy_constrained_integrator_test.py` — `simulate.py` integrator wiring.

Full Stokesian Dynamics:
- `tests/sd_test.py` — one focused suite covering independent near-field
  references, pair and many-body resistance, analytic sphere limits,
  constrained-RPY reduction, implicit/RFD drift contracts, live shear, both public
  integrators, near-field fast paths and solver reporting. Analytic pair and
  many-body covariance checks cover the production near-field Brownian sampler
  in both precisions; it no longer uses a truncated Lanczos square root.
- `tests/sd_saddle_test.py`, `tests/sd_nearfield_test.py`,
  `tests/sd_brownian_test.py`, `tests/sd_shear_test.py`,
  `tests/sd_pair_sampling_test.py`, `tests/sd_failure_policy_test.py` —
  per-module checks, including the regression for a pair on the lubrication
  clamp row.
- `tests/sd_krylov_test.py`, `tests/sd_solver_diagnostics_test.py`,
  `tests/sd_preconditioners_test.py`, `tests/sd_ic0_test.py`,
  `tests/sd_solver_defaults_test.py` — outer solver, convergence verdicts and
  implicit derivatives; preconditioner factory, Chebyshev recurrence and
  certified bounds; sparse IC(0); default-solver convergence near contact.

Shared diagnostics live in `tests/rpy_test_utils.py`. Slow physical-validation
tests are marked `@pytest.mark.slow`; run them with, e.g.:

```bash
pytest tests/rpy_test.py -m "slow" -v
```

> **Run the `rpy_*` and `sd_*` test files in separate pytest invocations.** The
> `sd_*` modules force 64-bit precision at import time while the `rpy_*` modules
> adapt to whatever is already set. Collecting both in one run bakes in
> 32-bit `REAL_DTYPE` and *then* enables x64, producing dozens of spurious
> tolerance failures. Each group passes on its own:
>
> ```bash
> pytest tests/sd_test.py tests/sd_*_test.py
> JAX_ENABLE_X64=1 pytest tests/rpy_test.py tests/rpy_constrained_test.py
> ```
