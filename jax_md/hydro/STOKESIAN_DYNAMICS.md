# Fast Stokesian Dynamics in `jax_md.hydro`

This note explains the Fast Stokesian Dynamics (FSD) implementation in this
directory. It is written for a scientific programmer who is comfortable with
linear operators, iterative solvers, and Brownian dynamics, but who may not know
the Stokesian Dynamics method in detail.

The implementation follows the Fiore and Swan FSD structure:

1. Use a positively split Ewald Rotne-Prager-Yamakawa (RPY) grand mobility for
   the far field.
2. Add the short-ranged lubrication resistance missing from that far-field
   approximation.
3. Solve the resulting resistance problem as a matrix-free saddle-point system.
4. For Brownian dynamics, inject far-field slip noise and near-field Brownian
   force, then compute thermal drift by differentiating the fixed-configuration
   saddle solve. Centred random finite difference (RFD) remains available as a
   fallback.

The most relevant files are:

| File | Role |
| --- | --- |
| `rpy.py` | Public split-Ewald RPY mobility builder and grand-mobility plumbing. |
| `rpy_real_det.py` | Force-only real-space RPY mobility. |
| `rpy_real_det_dipole.py` | Real-space grand mobility for force plus couplet moments. |
| `rpy_wave_det.py` | Force-only Spectral Ewald wave-space mobility. |
| `rpy_wave_det_dipole.py` | Wave-space grand mobility for force plus couplet moments. |
| `rpy_moments.py` | Couplet, torque, stresslet, strain, and flat-coordinate conventions. |
| `sd_nearfield_table.py` | Loads and interpolates the FSD lubrication table. |
| `sd_nearfield.py` | Matrix-free near-field lubrication resistance `R^nf`. |
| `sd_saddle.py` | Deterministic FSD saddle-point solve. |
| `sd_brownian.py` | Brownian FSD step: split noise plus implicit tangent drift (RFD fallback). |
| `sd_nearfield_stoch.py` | Analytic pair factors for near-field Brownian force. |
| `simulate.py` | User-facing `simulate.sd` and `simulate.sd_with_shear` wrappers. |

The original FSD code (Fiore & Swan, C++/CUDA) is the reference
implementation used for comparison. The
closest source-file correspondences are:

| JAX file | FSD file(s) |
| --- | --- |
| `sd_nearfield_table.py`, `data/extract_legacy_resistance_table.py` | `Stokes_ResistanceTable.cc` |
| `sd_nearfield.py` | `Lubrication.cu` |
| `sd_saddle.py` | `Saddle.cu`, `Precondition.cu`, `Solvers.cu` |
| `sd_brownian.py` | `Brownian_FarField.cu`, `Brownian_NearField.cu`, `Integrator.cu` |
| `rpy_*` | `Mobility.cu` and helpers |

## Internal Code Map

Where to find each piece inside the `sd_*` files. All names are module-level
functions unless noted; each carries a docstring with its conventions.

`sd_nearfield.py`:

| Piece | Where |
| --- | --- |
| Dimensional prefactors | `_kim_karrila_prefactors` (docstring explains the uniform Brady-Bossis scaling) |
| Scalar dimensionalization | `_dim_scalars` (all 22 table columns; family = second letter of the column name) |
| Pair tensor families | `_a_block` (A and C), `_g_tensor`, `_h_tensor`, `_m_tensor` |
| 5-basis projections | `_project_su`, `_project_se` |
| 11x11 block packing | `_assemble_gen_block` |
| Per-edge block orchestrator | `_build_pair_operators` (calls all of the above) |
| Fixed-configuration precompute | `PreparedNearField`, `apply_prepared_blocks`, `apply_prepared_blocks_FU`, `prepared_diag_FU` |
| Builder | `build_nearfield_resistance` (neighbor list, edge geometry, `apply_fn` + its attached methods) |

`sd_saddle.py` (the module docstring carries the same map with more detail):

| Piece | Where |
| --- | --- |
| `B` / `B^T` projectors | `rot_embed`, `b_apply`, `bt_apply`, `stresslet_from_moment` |
| Input normalization | `_resolve_e_inf`, `_normalize_solve_inputs` |
| Operator factories | `_make_real_grand_mv`, `_make_wave_grand_mv`, `_make_grand_mv` (far field), `_make_rnf` (near field, one `prepare` pass) |
| Saddle matvec / RHS / add-back | `_saddle_operator`, `_saddle_rhs`, `_ambient_addback` |
| Preconditioners | `_block_ldl_pinv` (one shared block-LDL apply) + the Schur solves: jacobi inline, diagonal inline, `_make_cheb_schur_solve` (+ `_cheb_bounds`), `_make_ic0_schur_solve` |
| Builder | `build_saddle_solve` (jitted `_body_impl`/`_device_body`, `solve_fn`, attached `mobility_tangent`, eager `count_iterations`) |
| Host IC(0) machinery | `assemble_stilde`, `_ic0`, `Ic0Preconditioner`, `build_ic0_from_state` |

`sd_brownian.py`:

| Piece | Where |
| --- | --- |
| Far-field slip sampler | `make_far_field_slip_sampler` (+ `far_field_slip` single draw) |
| Near-field force sampler | `make_nearfield_brownian_sampler` (+ `nearfield_brownian_force`) |
| Implicit tangent drift | `implicit_drift` (+ `solve_fn.mobility_tangent`) |
| RFD drift fallback | `rfd_drift` |
| Advection frame helper | `_sd_coordinate_velocity` |
| Timestep builder | `build_sd_brownian_step` (jitted `_step_core` + eager `step_fn` wrapper) |

The eager `count_iterations` harness and the jitted solve share
`_saddle_operator` / `_saddle_rhs` / the preconditioner factories, so the
validated operator is the solved operator by construction.

## Physical Problem

The particles are monodisperse rigid spheres of radius `a` in a Newtonian fluid
of viscosity `eta`. In the overdamped limit there is no inertia. Velocities are
determined instantaneously by a hydrodynamic resistance problem.

The full Stokesian Dynamics resistance couples particle translational and
angular velocities to applied forces and torques:

```text
[F, L] = R_FU [U, Omega] + imposed-flow terms.
```

The FSD approximation used here writes the resistance as

```text
R_FU = B^T M^{-1} B + R^nf_FU.
```

Here:

- `M` is the far-field grand mobility. It maps force and couplet moments to
  translational velocities and velocity gradients.
- `B` embeds rigid particle velocity degrees of freedom `[U, Omega]` into the
  grand velocity space used by `M`.
- `R^nf_FU` is the short-range near-field lubrication correction. It is
  pairwise additive and nonzero only for separations below `r_lub = 4a`.

This formula should be read as an operator identity. The implementation never
forms `M^{-1}` or `R_FU` as dense matrices in production paths.

## Coordinate Spaces and Conventions

There are three closely related vector spaces. Keeping them distinct prevents
most sign and factor-of-two mistakes.

### Moment space: flat 11 coordinates

The far-field grand mobility works on an 11-component vector per particle:

```text
q11 = [F(3), C(8)]
```

`F` is a Cartesian force. `C` is a traceless 3x3 couplet tensor represented in an
8-dimensional Frobenius-orthonormal basis. The helpers are in `rpy_moments.py`:

- `grand_to_flat(U, D)` packs `[U, D]` into flat-11 coordinates.
- `flat_to_grand(q11)` unpacks `[F, C]`.
- `couplet_to_orthonormal` and `orthonormal_to_couplet` convert the 8
  orthonormal tensor coordinates.

The orthonormal basis matters because GMRES and Lanczos use Euclidean dot
products. In these coordinates the grand mobility is symmetric. The FFT grid
internally uses a different "drop-zz" 8-component storage for efficiency, but
that representation is not used as the solver coordinate system.

### Rigid FU space: flat 6 coordinates

The saddle solve's physical rigid variables are

```text
u6 = [U(3), Omega(3)]
f6 = [F(3), L(3)]
```

`U` is translational velocity, `Omega` is angular velocity, `F` is force, and
`L` is torque.

### Near-field generalized space: flat 11 coordinates

The near-field resistance maps generalized velocities to generalized forces:

```text
g11 = [U(3), Omega(3), E5(5)]
h11 = [F(3), L(3), S5(5)]
```

`E5` and `S5` are the rate-of-strain and stresslet in the 5-dimensional
orthonormal symmetric traceless basis from `stresslet_basis()`.

### Couplet, torque, stresslet, and gradient definitions

The couplet split is

```text
C = S - (1/2) eps . L
```

where `S` is the symmetric traceless stresslet tensor and `L` is torque. The
inverse torque extraction is

```text
L_k = - eps_kmn C_mn.
```

The velocity gradient convention is

```text
D_ij = du_i / dx_j
E = sym(D)
Omega_k = -(1/2) eps_kij D_ij.
```

These choices match the FSD physical convention and keep the grand mobility
symmetric in `(F, L, S) -> (U, Omega, E)` coordinates.

## The `B` and `B^T` Operators

`sd_saddle.py` defines the exact adjoint pair:

```text
B [U, Omega] = grand_to_flat(U, rot_embed(Omega))
rot_embed(Omega)_ij = - eps_ijk Omega_k

B^T [F, C] = [F, L],
L_k = - eps_kmn C_mn
```

In code:

- `rot_embed(omega)` is the physical rigid-rotation velocity gradient. It is
  `2 * torque_to_couplet(omega)` because `torque_to_couplet` embeds a torque
  couplet with the `-1/2 eps` factor.
- `b_apply(u6)` implements `B`.
- `bt_apply(q11)` implements `B^T`.

`tests/sd_test.py` validates these conventions through the reciprocal grand
resistance blocks, the exact constrained-RPY reduction, and an improper
reflection where angular velocity must transform as a pseudovector.

## Far-Field Grand Mobility

The far-field operator is the split-Ewald RPY grand mobility

```text
M = M^r + M^w.
```

It maps force and traceless couplet moments to velocities and velocity
gradients:

```text
[U, D] = M [F, C].
```

### Real-space part

The real-space part is in `rpy_real_det.py` and
`rpy_real_det_dipole.py`.

For force-only RPY, the pair block has the form

```text
M^r_ij F_j = (1 / (6 pi eta a))
             [F1 F_j + (F2 - F1) (F_j . rhat) rhat]
```

where `F1` and `F2` are Fiore closed-form Ewald coefficients. The grand version
adds:

- `UC`: velocity from a couplet, using `G1`, `G2`.
- `DF`: velocity gradient from a force, the adjoint of `UC` with the code's
  fixed sign convention.
- `DC`: velocity gradient from a couplet, using `K1`, `K2`, `K3`.

The real-space matvec uses neighbor lists and either lattice-image accumulation
or a minimum-image kernel, depending on the cutoff and box. State is stored in
`RealSpaceState`, including the neighbor list, lattice indices, current box, and
the compiled core function.

### Wave-space part

The wave-space part is in `rpy_wave_det.py` and
`rpy_wave_det_dipole.py`. It uses Spectral Ewald quadrature and has the factored
form

```text
M^w = D^dagger P^dagger B P D.
```

The pieces are:

- `D`: spread particle data to an FFT grid using Gaussian Spectral Ewald
  stencils.
- `P`: apply particle shape factors.
- `B`: apply the Hasimoto-screened Stokeslet with transverse projection.
- `D^dagger`: inverse FFT and gather grid data back to particles.

For force-only RPY:

```text
Pshape(k) = sinc(|k| a)
H(k, xi) = (1 + (|k| / (2 xi))^2) exp(-( |k| / (2 xi) )^2)
B(k) = H(k, xi) (I - khat khat) / (eta V |k|^2)
```

The zero mode is set to zero.

For the grand mobility, the force density and readout are

```text
f_hat_m = Pshape F_m - i Pdip C_mn k_n
D_hat_ij = + i Pdip k_j u_hat_i
Pdip(ka) = 3 (sin(ka) - ka cos(ka)) / (ka)^3.
```

The `-i` source map and `+i` gradient readout are adjoints, so the grand
wave-space operator is symmetric positive semidefinite.

### Live shear and deformed boxes

For static boxes, wave modes are cached in `WaveSpaceState`. For live
Lees-Edwards shear, the code must not reuse reciprocal vectors from the base
box. The SD path uses `_apply_wave_exact_grand` and
`_sample_wave_grand_noise` to rebuild the wave-space mode factors for the
current deformed reciprocal lattice while reusing static grid metadata such as
FFT sizes and stencil support.

The real-space and near-field states also carry the live box matrix so minimum
images and neighbor-list updates are consistent with the deformed geometry.

## Near-Field Lubrication Resistance

The near-field resistance is implemented in `sd_nearfield.py` and tabulated by
`sd_nearfield_table.py`.

### What the table contains

The committed file `jax_md/hydro/data/resistance_table_legacy.npz` is the legacy
regression reference extracted from FSD's `Stokes_ResistanceTable.cc` by
`data/extract_legacy_resistance_table.py`. It is retained for comparisons, but is not
used by default.

It contains 22 scalar functions at 1000 center-to-center distances

```text
s = r / a
gap = s - 2
gap in [1e-4, 2.0]
s in [2.0001, 4.0]
```

The columns are:

```text
XA11 XA12 YA11 YA12 YB11 YB12 XC11 XC12 YC11 YC12
XG11 XG12 YG11 YG12 YH11 YH12 XM11 XM12 YM11 YM12 ZM11 ZM12
```

These scalars are already the near-field correction

```text
R^nf = R^{2B, exact} - Rbar^{2B, far-field}.
```

That is, they are not the full two-body resistance. They are the missing
short-range piece that must be added to the far-field approximation.

The production `resistance_table.npz` is independently regenerated by
`data/generate_resistance_table.py`. It contains 2000 log-gap points over
`gap in [1e-8, 2]`: corrected Townsend near-field expressions through `0.01`,
a slope-limited bridge over `0.01..0.02`, and a JAX port of Wilson's
Lamb/reflection method thereafter. The generator also constructs and subtracts
the two-body FTS far-field resistance and removes its regenerated value at the
`s=4` cutoff. No rows are copied from the FSD archive.

Normal SD operator construction loads only this regenerated table. The legacy
archive is never read at runtime; the generator accepts it as an optional
offline comparison input through `--legacy-reference`.

### Difference from FSD's production clamp

FSD's CUDA kernels clamp very small gaps to row 232 of the legacy table,
corresponding to a roughness-regularized distance near `s = 2.000997`. This JAX
implementation uses the full production table from row 0 in float64.

This is an intentional difference. In float64 the runtime applies no additional
roughness clamp beyond the production table's minimum gap of `1e-8`. In
float32, `REGULARIZATION_INDEX` selects the first row at or above a gap of
`1e-5`, avoiding unresolved center-to-center spacing near `r/a = 2`.

Set `JAX_MD_SD_MIN_GAP` before importing `jax_md.hydro` to raise this minimum
gap. Its value is the surface gap in units of the radius `a`; the code respects
the precision floor and rounds upward to the next available table row. For
example, `JAX_MD_SD_MIN_GAP=0.001` selects a gap near `0.00100896` in the
committed table. Below that gap the resistance is constant. This changes both
the physical resistance and its Brownian covariance.

### Interpolation

Given a separation `r`, `interpolate_scalars` computes:

```text
s = r / a
gap = s - 2
ind = floor(log10(gap / xi_min) / dr)
```

The index is clipped so that `ind` and `ind + 1` are valid. The value is then
linearly interpolated in the raw distance `s`, matching the FSD interpolation
contract.

The caller, not the table, enforces the lubrication cutoff:

```text
r < r_lub,   r_lub = 4a by default.
```

### Pair tensor construction

`_build_pair_operators(rhat, scalars, a, eta)` builds two `(11, 11)` blocks per
directed edge:

```text
h_i += R_self(i <- j)  g_i
     + R_cross(i <- j) g_j.
```

The unit vector `rhat` points from receiver particle `i` to sender particle
`j`, the same convention used in FSD's `Lubrication.cu`.

The tensor families are:

| Family | Block meaning |
| --- | --- |
| `A` | force from translation (`F-U`) |
| `B` | force/torque cross coupling (`F-Omega`, `L-U`) |
| `C` | torque from rotation (`L-Omega`) |
| `G` | stresslet from translation and force from strain (`S-U`, `F-E`) |
| `H` | stresslet from rotation and torque from strain (`S-Omega`, `L-E`) |
| `M` | stresslet from strain (`S-E`) |

The implementation writes the FSD tensor forms in vectorized `jax.numpy`
einsums and projects stresslet/strain tensors onto the orthonormal 5-basis.

The dimensional prefactors are a uniform Brady-Bossis scaling:

```text
A: 6 pi eta a
B: 6 pi eta a^2
C: 6 pi eta a^3
G: 6 pi eta a^2
H: 6 pi eta a^3
M: 6 pi eta a^3
```

This uniform scaling preserves the near-contact rank-one squeeze cancellation.
The comments in `sd_nearfield.py` explain why the textbook-looking
`pi eta (2a)^k` prefactors are not used here.

### Matrix-free apply

`build_nearfield_resistance` returns `(init_fn, apply_fn)`.

`init_fn` allocates a **Dense** neighbor list for the cutoff `r_lub` by default.
`neighbor_format=Sparse` is available and is the faster option on heterogeneous
configurations; the two agree **bit-for-bit**, since they enumerate the same
directed edges and segment-sum over the same receiver partition in the same
order, so the choice is purely a cost/allocation trade-off.

The edge count `E` sets the cost of every near-field matvec, and the
Chebyshev-Schur preconditioner does `cheb_degree` of them per GMRES iteration
(~1e4 per SD step). `Dense` sizes `E = N * max_k` from the single most-crowded
particle, so clustered configurations (gels) pay worst-case occupancy on *every*
particle — measured 2-3x more edges streamed than live, a penalty no capacity
multiplier can remove. `Sparse` sizes from the true pair count instead.

The flip side is that the two formats scale `capacity_multiplier` differently:
Dense's `N * max_k` buffer carries several times the live edge count as
*accidental* overflow slack, whereas Sparse headroom is on the *total* pair count
(1.25 really is 25%). Under Sparse, on runs whose coordination grows
(aggregation, quenches), size from the expected *final* pair count and check
`did_buffer_overflow`.

`OrderedSparse` is rejected: it keeps only `i < j`, and the matvec segment-sums
over receivers, so it needs both `i->j` and `j->i`.

With a shearing `box_fn`, allocation uses a worst-case shear neighbor box to
reduce capacity changes during a run.

`apply_fn(state, positions, gen_velocity, **kwargs)`:

1. Updates the neighbor list.
2. Flattens the neighbor list to directed receiver/sender edges. For Sparse,
   `jax_md` packs `idx = stack((receiver_idx, sender_idx))` with `sender_idx`
   the broadcast `arange(N)` *centre* — the opposite of the naming used here —
   so `idx[1]` is the receiver `i` and `idx[0]` the sender `j`, which makes the
   edge list agree with the Dense one (whose receiver is the row index).
   Overflow slots set *both* entries to `N`, so `partition.neighbor_list_mask`'s
   `idx[0] < N` test covers both gathers.
3. Computes minimum-image displacements under the current box.
4. Masks self edges and edges outside `r_lub`.
5. Interpolates the 22 scalars.
6. Builds per-edge pair blocks.
7. Segment-sums edge contributions into an `(N, 11)` generalized force.

For repeated matvecs at a fixed configuration there are two amortization
levels:

- `apply_prepared` reuses the already-built neighbor list (skips the update)
  but still re-derives geometry, table lookups, and blocks per matvec.
- `prepare` runs geometry + table + block assembly once and returns a
  `PreparedNearField` (pre-summed self blocks + masked per-edge cross blocks);
  `apply_blocks` / `apply_blocks_FU` then reduce each matvec to
  gather -> batched block multiply -> segment-sum. This is what the saddle
  solve and the Brownian step use on their hot paths, and one prepared object
  can be shared across consumers at the same configuration (see
  `solve_fn(..., prepared_nf=)` below).

The near-field builder also exposes `prepared_diag_FU`, `diagonal_FU_prepared`
and `diagonal_FU_mask_prepared`, which are used by the Schur preconditioner and
the near-field Brownian square root.

## Deterministic Saddle-Point Solve

`sd_saddle.build_saddle_solve` constructs the deterministic FSD resistance
solver.

The unknowns are:

```text
q11: far-field generalized moments, shape (N, 11)
u6 : relative rigid velocities [U, Omega], shape (N, 6)
```

The matrix is

```text
A = [ M       B        ]
    [ B^T    -R^nf_FU ]
```

and the matvec is implemented as

```text
top = M q + B u
bot = B^T q - R^nf_FU u.
```

For a deterministic solve with applied force/torque `fp6 = [F^P, L^P]` and
imposed strain `E_inf`, the right-hand side is

```text
b1 = [0, E_inf]                  in flat-11 grand velocity space
b2 = -(fp6 + R^nf_FE E_inf)      in FU force/torque space
```

The solve returns `u = [U_rel, Omega_rel]`. It is relative to the imposed
background flow. The background add-back is reported in `info`:

```text
U_inf = L_inf r
Omega_inf = (1/2) curl u_inf.
```

`E_inf` is the symmetric rate-of-strain used in the resistance RHS. `L_inf` is
the full ambient velocity gradient used for `U_inf` and `Omega_inf`. If `L_inf`
is not supplied, the code defaults it to the symmetric `E_inf`, which has no
ambient vorticity.

### Stresslet reconstruction

After GMRES, the total hydrodynamic stresslet is

```text
S = S^ff - R^nf_SU u + R^nf_SE E_inf.
```

Here `S^ff` is extracted from the far-field moment `q11`. The near-field
`SU` and `SE` applies are skipped when `return_stresslet=False`, because they
cost extra near-field matvecs.

### Brownian mean stresslet

At `kT > 0` the reported stresslet additionally carries the mean Brownian
stresslet (Foss & Brady 2000, Eq. 10c):

```text
<S^B> = -kT div(R_SU R_FU^{-1}).
```

Expanding by the product rule (with the FSD far/near splitting) gives three
terms: the far-field response divergence, `R^nf_SU div(R_FU^{-1})`, and
`(grad R^nf_SU) : R_FU^{-1}`. The last two diverge like `1/gap` near contact
with opposite signs and cancel at leading order (in a scalar caricature
`f = A/xi`, `g = B xi`: `f g' = +AB/xi`, `f' g = -AB/xi`, while `(fg)' = 0`).
What survives is much weaker sub-leading growth — measured on a two-sphere
pair (f64): the uncancelled shortcut term overstates the true drift stresslet
by ~15x at gap `1e-2 a` and ~35x at `1e-3 a`, growing ~11x per gap decade
(the 1/gap singularity) versus ~5x for the true term (comparable to the drift
velocity's own near-contact growth).

The default Brownian step samples the full divergence with the directional
stresslet derivative

```text
S5_drift = kT D_q[S(q; R_FU(q)^{-1} dq)][dq_position].
```

It is obtained from the same fixed-configuration response and tangent equations
that produce the implicit drift velocity. Differentiating the complete
stresslet assembly carries all three product-rule terms, including derivatives
of the near-field blocks, so the near-contact `1/gap` cancellation occurs in
the differentiated expression. With `drift_method='rfd'`, the equivalent
centred estimator `(kT / eps) (S5_plus - S5_minus)` is read from the same two
displaced solves as the RFD velocity. Like the fluctuating stresslet,
`S5_drift` is a noisy single-sample estimate per step: only time averages are
physically meaningful.

### Public API

Typical deterministic use:

```python
from jax_md import space
from jax_md.hydro import build_saddle_solve
import jax.numpy as jnp

box = jnp.eye(3) * 20.0
space_fns = space.periodic_general(box, fractional_coordinates=True)

init_fn, solve_fn = build_saddle_solve(
    space_fns, a=1.0, eta=1.0, xi=0.6, P=16, Mgrid=48)

state = init_fn(positions_frac)
U_rel, Omega_rel, S5, q11, info = solve_fn(
    state, positions_frac, force=forces, torque=torques)

U_total = U_rel + info["U_inf"]
Omega_total = Omega_rel + info["Omega_inf"]
```

The solve function also accepts:

- `E_inf`: imposed rate-of-strain, as `(3, 3)` or `(N, 5)`.
- `L_inf`: full ambient velocity gradient for add-back.
- `x0`: warm start `(q11, u6)`.
- `zero_nearfield=True`: diagnostic reduction to far-field stresslet-constrained
  mobility.
- `preconditioner`: one of `'cheb'`, `'diag'`, `'ic0'`, or `'jacobi'`.
- `slip_top` and `extra_force`: Brownian-noise injections used by
  `sd_brownian.py`.
- `prepared_nf`: near-field blocks already built by
  `solve_fn.nf_apply.prepare(state.nf, positions)`, letting several consumers
  at one fixed configuration share a single prepare pass (the Brownian step
  does this). Must match the positions and box the solve uses; default `None`
  prepares internally.

### Preconditioners

The exact saddle Schur complement is expensive because it contains `M^{-1}`.
The preconditioners approximate

```text
M^{-1} ~= D = diag(6 pi eta a, 4 pi eta a^3, (20/3) pi eta a^3),
S_tilde = Z + R^nf_FU,   Z = B^T D B = diag(6 pi eta a, 8 pi eta a^3).
```

`D` is the inverse self mobility of one isolated sphere on the force,
antisymmetric-couplet and symmetric-couplet rows of the moment layout, and
`Z` is its Stokes drag on translation and rotation
(`sd_preconditioners.sphere_drag`).

The code uses a block-LDL inverse of the approximate saddle matrix. The
available Schur approximations are:

| Name | Description |
| --- | --- |
| `jacobi` | Uses only `Z`. Cheapest and weakest. |
| `diag` | Uses `Z + diag(R^nf_FU)`. Fully on-device. |
| `cheb` | Default. Matrix-free second-kind Chebyshev polynomial of `Z + R^nf_FU`, Jacobi-scaled. Fully on-device and jittable. |
| `ic0` | Host-side RCM plus zero-fill incomplete Cholesky of a truncated `Z + R^nf_FU` with cutoff `r_p = 2.1a` by default. Good for validation, not the default production path. |

The `ic0` path mirrors FSD's RCM/incomplete-Cholesky preconditioner most
closely, but it uses SciPy on the host and is applied through `jax.pure_callback`.
The Brownian timestep rejects `ic0` because the timestep is jitted end-to-end.

### State refresh

`solve_fn.refresh_state(state, positions, **shear_kwargs)` updates real-space
and near-field neighbor lists with shape-preserving `.update()` calls. This is
important for JIT reuse: reallocating neighbor lists changes array shapes and
can trigger recompilation.

If a neighbor-list buffer overflow flag is raised, the user must reallocate by
calling the original `init_fn` again with more capacity.

## Brownian Fast Stokesian Dynamics

`sd_brownian.py` implements the overdamped Brownian step.

The target stochastic velocity covariance is

```text
Cov([U, Omega]) = (2 kT / dt) R_FU^{-1}.
```

The method samples this without forming `R_FU^{-1/2}`. It uses the Fiore-Swan
split:

1. Draw a far-field slip in the saddle top block:

   ```text
   U_B^ff ~ N(0, (2 kT / dt) M).
   ```

2. Draw a near-field Brownian force in the saddle bottom block:

   ```text
   F_B^nf ~ N(0, (2 kT / dt) R^nf_FU).
   ```

3. Solve the same saddle system with `slip_top=U_B^ff` and
   `extra_force=F_B^nf`, plus deterministic applied forces.

4. Add the thermal drift `kT div R_FU^{-1}` using an implicit directional
   derivative by default, or centred RFD when explicitly requested. The
   diagnostic-only `drift_method='none'` path omits this term while retaining
   both Brownian-noise contributions.

### Far-field slip sampler

`make_far_field_slip_sampler` returns a sampler for flat-11 grand slip with
covariance `(2 kT / dt) M`.

It reuses the existing positively split grand mobility sampler:

- real-space part: Lanczos square root of `M^r`;
- wave-space part: analytic Fourier square root of `M^w`;
- live shear: exact deformed-box wave-space noise via `_sample_wave_grand_noise`.

The far-field sample is injected into the saddle top block, whose units are
grand velocities `[U, D]`.

### Near-field Brownian force sampler

`make_nearfield_brownian_sampler` samples

```text
F_B^nf ~ N(0, (2 kT / dt) R^nf_FU)
```

in `(N, 6)` force/torque space.

The default `nf_method='pair'` uses independent pair sampling, as described
in Fiore & Swan (2019), equations (4.9)-(4.10). For equal spheres there is no
need to factor a general 12x12 matrix: the normalized collective and relative
modes `U+/- = (U_i +/- U_j)/sqrt(2)` couple to `Omega-/+`. Longitudinal modes
have eigenvalues `XA11 +/- XA12` and `XC11 -/+ XC12`. In each transverse
plane the block is

```text
[[YA11 +/- YA12, YB11 +/- YB12],
 [YB11 +/- YB12, YC11 -/+ YC12]].
```

The torque coordinate is rotated by `rhat cross Omega`. Each PSD 2x2 block
has the analytic symmetric square root
`sqrt(K) = (K + sqrt(det(K)) I) / sqrt(trace(K) + 2 sqrt(det(K)))`,
with explicit zero handling and scaling for numerical stability. Physical
radius/viscosity factors are applied before factorization. Cross products
avoid choosing a tangent frame. Independent Gaussian vectors in these modes
are transformed back to both particle forces/torques and summed over pairs.
Thus `Cov(F) = (2kT/dt) sum_pair R_pair = (2kT/dt) R_nf`, up to roundoff.

Prepared neighbor buffers pack each unordered pair once into a fixed capacity
of half the directed-edge capacity. Padded pairs have zero coefficients and
isolated particles receive exactly zero force. The additional prepared storage
is 13 floating-point values and two indices per pair-capacity slot. All work
is vectorized and jittable; there is no global near-field square root, Lanczos
stopping criterion, or host factorization. Fixed-layout RNG replay is
deterministic, but individual draws differ from the former sampler and can
also differ between neighbor layouts.

`nf_method='lanczos'` retains the approximate legacy diagnostic path with
diagonal conditioning and the isolated-particle shift/projector. `nf_iters`
and the near-field use of `lanczos_tol` apply only to that option. The
standalone sampler's `preconditioned=False` with no explicit method retains
the bare Lanczos reference. The analytic production sampler does not depend
on an iteration cap or tolerance, so it removes both premature stopping and
cap exhaustion. The far-field Lanczos algorithm is unchanged.

### Implicit thermal drift

For a standalone derivation from the overdamped Langevin equation through the
FSD tangent solve, including solver, stochastic, discretization, timestep, and
floating-point errors, see
[`IMPLICIT_THERMAL_DRIFT.md`](IMPLICIT_THERMAL_DRIFT.md).

The default `implicit_drift` estimates `kT div R_FU^{-1}` without a finite-
difference step.  For a Gaussian generalized direction `dq6`, let `dq_pos` be
its translational part and solve the random response

```text
A(q) x = (0, -dq6).
```

Differentiating this equation along `dq_pos` gives

```text
A(q) x_dot = -D_q[A(q) x][dq_pos].
```

The response and tangent right-hand sides are solved with the same fixed saddle
operator and preconditioner.  `kT * x_dot.U6` is a single-sample estimator of
the mobility divergence.  The stresslet tangent includes both the response
through `x_dot` and the explicit directional derivative of `R^nf_SU(q) U6`, so
the near-contact product-rule cancellation is retained.

JAX-MD's real/near-field displacement functions interpret position tangents as
physical vectors even when positions are stored fractionally.  Spectral-Ewald
stencils consume fractional positions directly, so their tangent is converted
with `box^{-1} dq_pos`.  The box, neighbor indices, and preconditioner remain
fixed during the derivative.

The discretized resistance table, clamp, and spectral stencil are piecewise
differentiable.  At an exact interpolation or stencil boundary the implicit
method returns the active branch derivative, whereas centred RFD returns an
average of the two one-sided derivatives.  Generic configurations are away from
these measure-zero boundaries.

### RFD thermal drift fallback

With `drift_method='rfd'`, `rfd_drift` estimates

```text
kT div R_FU^{-1}
```

with a centered random finite difference.

It draws a Gaussian `dq6 = [dq_pos, dq_rot]`, displaces positions by

```text
q_plus  = q + (eps / 2) dq_pos
q_minus = q - (eps / 2) dq_pos
```

and solves two saddle problems with the same fixed generalized force RHS. The
drift is

```text
U_drift = (kT / eps) (U_plus - U_minus).
```

With `return_stresslet=True`, the same two solves also return the drift
stresslet

```text
S5_drift = (kT / eps) (S5_plus - S5_minus),
```

the single-sample estimator of `<S^B> = -kT div(R_SU R_FU^{-1})` described
under "Brownian mean stresslet". The estimator is unbiased for the full
divergence even though only positions are displaced: sphere hydrodynamics is
orientation-independent, so the rotational-coordinate terms of the divergence
vanish and the translational divergence (which `E[dq_pos dq6^T]` picks out) is
the whole answer.

The two displaced solves use fixed absolute GMRES tolerances. This is important:
the difference is divided by a small `eps`, so asymmetric residual errors from
warm-starting can dominate the drift if the solves are not controlled in an
absolute sense. The `1/eps` amplification acts on the stresslet difference
equally, so `S5_drift` is covered by the same discipline (pinned by the
velocity and stresslet directional-derivative oracle in `tests/sd_test.py`).

The displaced solves reuse the neighbor lists built at `q`; therefore
`rfd_epsilon` must be much smaller than the neighbor-list skin. The builder
rejects grossly large `rfd_epsilon` values.

That skin bound is far from the binding one. `rfd_epsilon` is constrained much
more tightly from above by the lubrication clamp and from below by the achievable
solve residual; the builder resolves it inside that window and warns when a
supplied value falls outside. See "The RFD step and the lubrication clamp are
coupled" under Parameters and Tuning.

### One timestep

`build_sd_brownian_step` returns `(init_fn, step_fn)`.

Each `step_fn` call:

1. Refreshes live shear state if needed.
2. Precomputes the near-field pair blocks once (`nf_apply.prepare`) and shares
   them across the near-field sampler, main solve, and fixed implicit operator.
   The RFD fallback re-prepares at each displaced configuration.
3. Splits the PRNG key into independent far-field, near-field, and drift keys.
4. Draws far-field slip and near-field Brownian force.
5. Runs one combined deterministic plus Brownian saddle solve, warm-started
   from the previous step's solution when the caller threads `info["x0"]`
   back in (the `simulate.py` wrappers do; matches the persistent solution
   buffer of the original FSD code). Convergence-only: the converged solution
   is unchanged.
6. Computes the implicit drift velocity *and* drift stresslet from a random-
   response solve and a same-operator tangent solve.  With the RFD fallback it
   instead uses two displaced saddle solves.  Both expose the complete result
   as `info["S5_drift"]`.

   **Deviation from the original FSD code.** That implementation keeps only
   the coupling term `-R^nf_SU U_drift` (it feeds the drift-inclusive velocity
   into its near-field `RSU` kernel) and does not sample the stresslet tail of
   the RFD divergence. The shortcut retains one half of the canceling `1/gap`
   pair, leaving a spurious `1/gap` contribution in near-contact pair stress,
   and drops the far-field response divergence entirely — at `phi = 0.45`,
   `Pe = 1` the Brownian stress it corrupts is roughly half of `sigma_xy`
   (Foss & Brady 2000, Fig. 2). This implementation deviates deliberately: the
   full estimator costs only the stresslet assembly of solves that already run.
   The coupling term must never be re-added on top of `S5_drift` (double
   counting); `tests/sd_test.py` pins both the implicit and RFD velocity and
   stresslet directional derivatives.
7. Advances positions by an Euler-Maruyama update.
8. Refreshes neighbor lists for the new positions and returns the next state in
   `info["next_state"]`.

For static boxes, the coordinate update includes the ambient translational
add-back if `L_inf` was supplied. For live fractional Lees-Edwards shear, the
changing box basis already carries affine motion, so adding `U_inf` to
fractional coordinates would double-count the affine shear. The helper
`_sd_coordinate_velocity` implements this distinction.

## User-Facing Simulation Wrappers

Most users should call the wrappers in `simulate.py`.

### Free Brownian FSD

```python
from jax_md import energy, simulate, space
import jax.numpy as jnp

box = jnp.eye(3) * 20.0
displacement, shift = space.periodic_general(
    box, fractional_coordinates=True)

energy_fn = energy.soft_sphere_pair(
    displacement, sigma=2.0, epsilon=1.0)

init_fn, apply_fn = simulate.sd(
    (displacement, shift), energy_fn, dt=1e-3, kT=1.0,
    a=1.0, eta=1.0, xi=0.6, P=16, Mgrid=48)

state = init_fn(key, positions_frac)
state = apply_fn(state)
S5 = state.stresslet
```

### Lees-Edwards shear

```python
gamma_dot = 0.1
base_box = jnp.eye(3) * 20.0

displacement, shift, box_of = space.shearing(
    base_box,
    shear_schedule=lambda t: gamma_dot * t,
    fractional_coordinates=True,
    remap=True)

shear_vector_schedule = lambda t: (gamma_dot * t, 0.0 * t, 0.0 * t)

init_fn, apply_fn = simulate.sd_with_shear(
    (displacement, shift, box_of), energy_fn, dt=1e-3, kT=1.0,
    a=1.0, eta=1.0,
    shear_vector_schedule=shear_vector_schedule,
    xi=0.6, P=16, Mgrid=48)

state = init_fn(key, positions_frac)
state = apply_fn(state)
```

`simulate.sd_with_shear` computes the full ambient gradient

```text
L = dH/dt H^{-1}
E_inf = sym(L)
```

and forwards both to the Brownian step. The symmetric part drives the resistance
RHS; the full gradient drives translational and angular add-back.

## Comparison with the Original FSD Code

The JAX implementation is intentionally close to the FSD algorithm, but not a
line-for-line port.

### Same algorithmic structure

Both implementations perform:

1. Build/update lubrication neighbor lists and a saddle preconditioner.
2. Compute far-field grand mobility with PSE.
3. Apply near-field lubrication blocks `RFU`, `RFE`, `RSU`, `RSE`.
4. Assemble a saddle RHS containing imposed strain, applied force, and Brownian
   terms.
5. Solve the saddle system with GMRES.
6. Reconstruct stresslets from far-field and near-field contributions.
7. Use an implicit fixed-operator tangent for Brownian drift (centred RFD in the
   original FSD code and as an explicit fallback here).

In FSD this sequence is spread across `Stokes.cu`, `Integrator.cu`,
`Saddle.cu`, `Lubrication.cu`, `Precondition.cu`, and the Brownian source files.
In this repo it is concentrated in `sd_nearfield.py`, `sd_saddle.py`, and
`sd_brownian.py`, with the far-field mobility delegated to the `rpy_*` modules.

### Important implementation differences

| Topic | FSD | This repo |
| --- | --- | --- |
| Runtime | C++/CUDA/HOOMD, cuFFT/cuBLAS/cuSPARSE/CUSP. | JAX arrays and transformations, with SciPy only for optional host `ic0`. |
| Near-field table | Hard-coded arrays in `Stokes_ResistanceTable.cc`. | Regenerated from Townsend/Wilson expressions in `resistance_table.npz`; extracted `resistance_table_legacy.npz` is a regression reference. |
| Small-gap regularization | Production kernels clamp near contact to row 232. | Uses full committed table from row 0; clipping policy is explicit. |
| Near-field kernels | Separate `RFU`, `RFE`, `RSU`, `RSE` CUDA kernels. | One unified pair-operator builder over `[U, Omega, E] -> [F, L, S]`. |
| Moment basis | FSD arrays are organized as force/torque/stresslet blocks. | Solver algebra uses orthonormal tensor coordinates for symmetry. |
| Saddle preconditioner | RCM plus incomplete Cholesky is central. | Default is on-device Chebyshev Schur; optional `ic0` mirrors FSD for validation. |
| Brownian near-field sampling | Preconditioned Lanczos; pair sampling also described in Sec. 4.2. | Analytic equal-sphere pair factors, avoiding iterative error and general pair Cholesky; legacy Lanczos is diagnostic-only. |
| Live shear wave operator | FSD updates sheared grid vectors. | JAX exact live-box path rebuilds reciprocal mode factors for the current box. |
| State updates | CUDA work arrays and HOOMD neighbor lists. | Shape-preserving JAX neighbor-list updates to avoid recompilation. |

### Sign convention notes

The FSD source contains comments about corrected signs in lubrication and strain
handling. The JAX implementation expresses the near-field operator in the
symmetric `(U, Omega, E) -> (F, L, S)` convention. In this convention:

- self `SU` and `FE` blocks are transposes;
- cross `G` blocks use `XG21 = -XG12`, `YG21 = -YG12`;
- `H` is even, so `YH21 = YH12`;
- the saddle bottom RHS uses `-(F^P + R^nf_FE E_inf)`;
- total stresslet uses `S^ff - R^nf_SU u + R^nf_SE E_inf`.

The tests compare these tensor forms against a fixed non-unit FSD golden and
then pin all four end-to-end two-sphere grand-resistance blocks against literal
Townsend/Wilson references.

## Validation Tests

The SD-specific algorithm tests are consolidated in one file:

```bash
pytest tests/sd_test.py
```

The validation layers include:

- Analytic deep-gap limits, retained legacy FSD rows, cutoff behavior, a fixed
  tensor golden, the squeeze coefficient, and dimensional scaling.
- All four exact two-sphere grand-resistance blocks at near-contact and
  mid-range separation.
- Single-sphere translation, rotation and Einstein stresslet laws.
- Degenerate reduction to constrained RPY when `R^nf = 0`.
- Many-body reciprocity, positive definiteness and improper-reflection parity.
- Velocity and stresslet implicit and RFD directional derivatives, a deterministic
  near-field square-root check, and the neighborless projector.
- Live-shear consistency, both public integrators, near-field implementation
  equivalence, and truthful GMRES convergence reporting.

The former expected-failure test is now an exact many-body covariance-factor
check for both Dense and Sparse neighbor layouts. All supported table rows
are also checked against independently assembled 12x12 pair resistances in
float32 and float64, at non-unit radius and arbitrary directions. Detailed
far-field PSE covariance is tested in the lower-level `rpy_*` suites.

## Parameters and Tuning

### Ewald parameters

You may provide `xi`, `rcut`, `P`, `Mgrid`, `theta`, and `lattice_extent`
explicitly. If `xi` is omitted in the lower-level builder, provide
`n_particles` and `phi` so `estimate_rpy_params` can choose the split.

The estimator chooses:

- `rcut` from a real-space error target;
- FFT grid size from a wave-space cutoff;
- Spectral Ewald support `P` and Gaussian width from quadrature error bounds;
- larger support when a shear schedule can deform the box.

For production scripts, estimate once and pass the same parameters to
equilibration and shear phases. `examples/hydro/sd_shear_equilibrate.py` follows
that pattern.

### Near-field cutoffs

Defaults:

```text
r_lub = 4a
r_p   = 2.1a
```

`r_lub` is the full lubrication cutoff. `r_p` is only the truncated cutoff for
the optional `ic0`, `ic0_sparse` and `cg` preconditioners.

### Solver tolerances

The deterministic saddle solve uses restarted flexible GMRES with the
preconditioner on the right (`sd_krylov.py`, `sd_fgmres.py`). Important knobs:

- `gmres_tol`: relative tolerance on the physical residual of the main solve.
  The residual is not the velocity error: on contact-rich configurations a
  residual just below the default `1e-3` can leave velocity errors of tens
  of per cent (see [`PRECONDITIONERS.md`](PRECONDITIONERS.md)).
- `gmres_restart`, `gmres_maxiter`: Krylov budget, default `50 x 20 = 1000`
  iterations (the same budget as the original FSD code). The cycle loop exits
  as soon as the residual meets the target and the Krylov memory depends only
  on `restart`, so the cap costs nothing on solves that converge.
- `gmres_solve_method`: `'batched'` (default) completes every restart cycle
  and so usually lands far below `gmres_tol`; `'incremental'` leaves a cycle
  at the requested tolerance. Keep `'batched'` for the RFD solves.
- `preconditioner`: default `'cheb'`; see
  [`PRECONDITIONERS.md`](PRECONDITIONERS.md) for the other choices.
- `cheb_degree`, `cheb_bound`: default Chebyshev Schur controls. The
  interval's upper end is a certified Gershgorin bound computed from the
  prepared near-field blocks (`'gershgorin'`, default; `'block_gershgorin'`
  also takes the minimum with the Feingold–Varga block bound).

The solver stops on the true residual: it recomputes `b - Ax` after every
restart cycle and compares it with `max(tol ||b||, atol)`. Right
preconditioning keeps the scale of the preconditioner out of that test. The
original FSD code instead stops on CUSP's left-preconditioned residual
estimate `||M (b - Ax)||` compared with `tol ||b||`, so equal nominal
tolerances need not give equal accuracy. Every solve with `return_residual=True` (the default) reports

- `info['rel_residual']`: the true `||b - Ax|| / ||b||`, and
- `info['converged']`: that residual against `max(tol ||b||, atol)`, with no
  inner-solve breakdown,

and prints a warning when the solve returns unconverged. The solver's own
counters are under `info['krylov_*']` (`status`, `cycles`,
`outer_iterations`, `inner_iterations`, `inner_failures`,
`inner_tolerance_misses`); an inner solve that only misses its own tolerance
is counted but does not affect `converged`. `status` is 0 for
converged, 1 for finite non-convergence and -1 for a non-finite residual.
`info['gmres_info']` is 0 unless the residual is non-finite; it is not a
convergence signal. The RFD displaced solves retain
their bounded budget but report both true residuals and participate in the
step failure policy.

### Failed steps and persistent diagnostics

The Brownian step and both public SD integrators always halt on failure; there
is no `failure_policy` bypass. Main-solve and drift true-residual checks are
mandatory, even if an older caller passes `return_residual=False`. The step also
checks the real-space far-field Lanczos stopping verdict, the near-field
sampler verdict, non-finite outputs, and both real-space and lubrication
neighbor-list overflow flags at the input and proposed output configurations.

At the low-level step, `info['diagnostics']['accepted']` determines whether the
proposal was accepted. On failure, returned positions, `next_state`, and `x0`
retain their input values. Returned stresslet/velocity diagnostics describe the
failed attempt and must not be used as accepted observables.
`info['proposed_positions']` preserves the unaccepted proposal for debugging.

At the public `simulate.sd` / `simulate.sd_with_shear` level, the entire physical
state is retained: positions, Cartesian positions, neighbor state, stresslets,
warm start, RNG, time, and step count. Under shear this also rolls back the
proposed remap and box update. The failure is latched in `state.diagnostics`;
later calls skip numerical work and retain the first failed state and its
diagnostics. This is a
JAX-compatible state halt, **not a Python exception**. A fixed-length scan can
therefore contain repeated frozen states after a failure; check diagnostics
before using its output as a trajectory.

```python
state = apply_fn(state)
if bool(state.diagnostics['halted']):  # host-side inspection, outside jit
  raise RuntimeError(f"SD step failed: {state.diagnostics}")
```

No automatic timestep retry or fresh-noise resampling is performed. Investigate
the failure and restart from a valid checkpoint with corrected solver settings
or rebuilt neighbor capacity; do not repeatedly discard unfavorable Gaussian
draws. For debugging, inspect the failed proposal's low-level `info` rather
than advancing the public integrator through the failure. The far-field wave
sampler cache is prepared during initialization so the first public apply can
run directly inside `jit` or `lax.scan`.

Persistent diagnostics have a fixed scalar-only structure suitable for JAX
scan carries: `attempted`, `accepted`, `failed`, `ever_failed`, `halted`,
`residuals_checked`, individual convergence/overflow flags, main and drift
relative residuals, and far-/near-field iteration counts and relative iterate
changes. Before the first attempt, residuals are NaN and `attempted=False`.
Analytic near-field sampling has zero iterations. Far-field convergence is
still only the existing Lanczos stopping-rule verdict, **not an error bound**.
Raw far-field sampler diagnostics are also available at `info['far_field']`.

`failure_code` is a bit mask; multiple causes can be present:

| Bit value | Meaning |
| ---: | --- |
| 1 | Far-field square-root stopping criterion not met |
| 2 | Near-field sampler failure |
| 4 | Main true-residual criterion not met |
| 8 | Drift true-residual criterion not met |
| 16 | Real-space neighbor-list overflow |
| 32 | Near-field neighbor-list overflow |
| 64 | Non-finite input, sampled force, slip, solution, stresslet, or proposed position |

At zero temperature, unused thermal convergence verdicts do not reject a
finite deterministic step. This policy does not change the far-field algorithm,
solver tolerances, or the physical discretization.

A non-convergence warning on a contact-rich configuration usually indicates
saddle conditioning rather than an exhausted budget: with no small-gap clamp
the lubrication resistance diverges as `1/gap`, and raising the iteration cap
does not help. `JAX_MD_SD_MIN_GAP` is the lever there.

The default implicit response and tangent use the main saddle tolerance and
iteration budget.  There is no `1/eps` amplification or separate drift
tolerance.  For the RFD fallback, `rfd_atol` is more important than relative
tolerance because the drift is a finite difference of two velocities. In
float32 the code raises very tight tolerances to a reachable floor.

### The RFD step and the lubrication clamp are coupled

This section applies only to `drift_method='rfd'`.  `rfd_epsilon` and
`JAX_MD_SD_MIN_GAP` are not independent knobs. The RFD drift
is a centred finite difference of the saddle solve, so its step is bounded on
both sides, and the two bounds respond differently to the clamp:

- **Ceiling — set by the clamp.** Flattening `R^nf` below a surface gap leaves a
  corner where the plateau meets the diverging near-contact branch. A centred
  difference that straddles that corner converges to the average of the two
  one-sided slopes rather than to either, so shrinking the step does not repair
  it. The drift then comes out too large for pairs inside the plateau (whose
  true slope is nearly zero) and too small for pairs just outside it. The step
  must stay a fixed fraction below `a * clamp_gap`.
- **Floor — set by the achievable residual.** The drift divides by the step, so
  residual error in the displaced solves is amplified by `1/eps`. This only
  bites where the solve stalls: near contact, and in float32.

Because the saddle condition number grows as the clamp gap shrinks while the
length scale of the response shrinks with it, the clamp cancels out of the floor.
Raising the clamp lifts the ceiling directly but helps the floor only indirectly.
**When the window closes, widen the clamp — do not shrink `eps`.**

`build_sd_brownian_step` resolves this automatically on the RFD path.
`rfd_epsilon_bounds(a)`
returns `(floor, ceiling, clamp_gap)`; the default is the historical
`max(gmres_tol, 1e-4)` clipped into that window, landing on its geometric centre
when the historical value is too large. An explicitly supplied `rfd_epsilon` is
never overridden, only warned about. A closed window — the clamp tighter than the
precision can exploit — warns at build time and names the clamp value that opens
it. The resolved values are exposed on `step_fn` as `rfd_epsilon`,
`rfd_epsilon_floor`, `rfd_epsilon_ceiling`, `lubrication_clamp_gap`, and
`rfd_trust_gap` (the surface gap above which the drift is resolved); record them
in run metadata, since they come from a mix of arguments, dtype, and an
import-time environment variable.

With the implicit default, `step_fn.drift_method == 'implicit'` and the RFD
epsilon/floor/ceiling/trust-gap metadata are `None`. Non-default RFD-specific
arguments are warned about and ignored unless `drift_method='rfd'` is explicit.
`drift_method='none'` also leaves this metadata at `None` and returns exactly
zero `info['U_drift']` and `info['S5_drift']`. It is intended only for checking
the effect of the Itô drift; at nonzero temperature it generally does not
sample the correct equilibrium distribution.

To confirm the choice for a given system, sweep the step size at the production
configuration and look for a plateau in the drift magnitude. Hold the RFD
direction fixed across the sweep — it is a single-sample estimator, so
re-drawing per step compares samples rather than step sizes and hides the
plateau. No plateau means the window is closed.

### Neighbor-list capacity

The near-field and real-space operators rely on fixed-shape neighbor-list
buffers in jitted paths. Increase `capacity_multiplier` or `extra_capacity` if
you see buffer overflow.

## Limitations and Assumptions

- The near-field table and tensor code are monodisperse equal-sphere formulas.
- The implementation assumes 3D hydrodynamics.
- Periodic boxes are the intended geometry; shear is Lees-Edwards style through
  `space.shearing`.
- `r_lub` should fit within the minimum-image assumptions of the box.
- Brownian timesteps are jitted and therefore do not support the host `ic0`
  preconditioner.
- The RFD displaced solves reuse neighbor lists built at the undisplaced
  configuration, so `rfd_epsilon` must be small compared with the neighbor-list
  skin.
- In fractional live-shear coordinates, affine motion is carried by the changing
  box basis; adding `U_inf` again would double-count it.
- For detailed covariance or stresslet validation, enable 64-bit JAX before
  importing `jax_md`.

## Mental Model for Extending the Code

If you need to modify or extend this implementation, keep these invariants in
mind:

1. The far-field grand mobility must remain symmetric in flat-11 orthonormal
   coordinates.
2. `B` and `B^T` must remain an exact Euclidean adjoint pair.
3. The near-field table is already a subtracted correction. Do not add another
   far-field subtraction.
4. Near-field pair signs should be reasoned in the unified
   `[U, Omega, E] -> [F, L, S]` convention, not by copying isolated FSD lines
   without translating conventions.
5. The saddle bottom block is `B^T q - R^nf_FU u`.
6. Brownian far-field noise belongs in the top block; near-field Brownian force
   belongs in the bottom block.
7. Any preconditioned Brownian square root must preserve covariance after
   unwinding. Conditioning shifts must not leak into sampled physical rows.
8. Shape-preserving neighbor-list updates are part of the performance contract
   for jitted simulation loops.
