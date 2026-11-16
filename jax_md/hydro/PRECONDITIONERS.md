# Saddle-point preconditioners

The deterministic Stokesian Dynamics solve in [sd_saddle.py](sd_saddle.py)
solves the saddle system of Fiore & Swan (2019), Eq. 2.8,

```text
[ M     B   ] [ q ]   [ b1 ]
[ B^T  -Rnf ] [ u ] = [ b2 ],
```

where `M` is the far-field grand mobility (`11N` unknowns, including the
stresslet), `B` maps particle translation and rotation into the moment layout,
`B^T` is its adjoint, and `Rnf` is the near-field force/torque–velocity
lubrication resistance (`6N` unknowns). The system is solved by restarted
flexible GMRES ([sd_fgmres.py](sd_fgmres.py)) with the preconditioner applied
on the right. Every choice below uses the same outer solver.

A preconditioner changes the number and cost of the outer iterations, not the
equations. The solver recomputes the physical residual `b - A x` after every
restart cycle and accepts a solution only when
`||b - A x|| <= max(tol ||b||, atol)`. Truncating the lubrication inside a
preconditioner therefore never truncates it in the physical operator.

## Block structure

All preconditioners share one block factorisation and differ only in how
they approximate the inverse of the Schur complement.

The far-field inverse `M^-1` is modelled by the inverse self mobility of an
isolated sphere, the diagonal matrix `D` returned by
`sd_preconditioners.sphere_drag(a, eta)`:

```text
D = diag(6 pi eta a,           force rows (3)
         4 pi eta a^3,         antisymmetric-couplet rows (3)
         (20/3) pi eta a^3)    symmetric-couplet rows (5).
```

Its projection on translation and rotation is the Stokes drag of the sphere,

```text
Z = B^T D B = diag(6 pi eta a, 8 pi eta a^3),
```

because `B^T B` is 2 on the rotation rows. The positive Schur approximation is

```text
S_tilde ~ Z + Rnf,
```

which is Fiore & Swan (2019), Eq. 2.11, with a drag that carries the correct
power of `a` on each row. (The paper writes a single `zeta I` with
`zeta = 6 pi eta a`; the reference FSD code, in units of `a` and
`6 pi eta a`, adds 1 and 4/3 to the translation and rotation diagonals, which
is `Z`.) Given a right-hand side `(y1, y2)` the preconditioner computes

```text
t2 = y2 - B^T D y1
z2 = -S_tilde^-1 t2
z1 = D y1 - D B z2.
```

With `S_tilde` exact for the model, this is the exact inverse of
`[[D^-1, B], [B^T, -(S_tilde - B^T D B)]]`. The signs and drag factors are
part of the model: dropping them leaves the preconditioned spectrum on both
sides of zero.

## Choices

| Name | Approximation of `S_tilde^-1` | Execution | Fixed linear map |
| --- | --- | --- | --- |
| `cheb` (default) | Degree-24 Chebyshev polynomial of the Jacobi-scaled `Z + Rnf` | Device, jittable | Yes |
| `jacobi` | `Z^-1` (no lubrication) | Device, jittable | Yes |
| `diag` | `diag(Z + Rnf)^-1` | Device, jittable | Yes |
| `cg` | Inner conjugate gradients on `Z + Rnf` truncated at `r_p` | Device, jittable | No |
| `ic0_sparse` | Incomplete Cholesky of `Z + Rnf` truncated at `r_p` | Host setup once per configuration; device triangular solves | Yes |
| `ic0` | Same factor, applied on the host | Host callback in every application; for diagnostics | Yes |

The truncation radius `r_p` defaults to `2.1a` (Fiore & Swan 2019, Sec. 2.1);
the physical lubrication cutoff is `r_lub = 4a`.

### `jacobi` and `diag`

`jacobi` treats every particle as an isolated sphere. It costs almost
nothing per application and is adequate when lubrication is weak, but it
leaves all contact stiffness to GMRES.

`diag` divides by the six diagonal entries of `Z + Rnf` per particle. It
captures local resistance scales but not which combinations of motions are
stiff. For a pair coupled by a stiffness `k`,

```text
S_pair = zeta I + k [ 1  -1 ]
                    [-1   1 ],
```

the collective mode `(1, 1)` has eigenvalue `zeta` and the relative mode
`(1, -1)` has `zeta + 2k`, while both diagonal entries are `zeta + k`.
Dividing by the diagonal leaves their ratio unchanged when `k >> zeta`, and a
contact network contains many such modes.

### `cheb`: Chebyshev polynomial

`cheb` approximates `S_tilde^-1` by a fixed polynomial in the Jacobi-scaled
operator

```text
Dg = diag(Z + Rnf),    H = Dg^-1/2 (Z + Rnf) Dg^-1/2,
```

evaluated by the three-term Chebyshev recurrence of Saad (2003), Algorithm
12.1, with its first update changed to give a second-kind polynomial (see
*Polynomial* below). Each application costs `cheb_degree` (default 24) near-field products
and no far-field FFTs. The interval `[lo, hi]` that contains the spectrum of
`H` is computed once per configuration, so at a fixed configuration the
preconditioner is a fixed linear map.

**Interval.** `lo = min(Z / Dg)` is a lower bound because `Rnf` is positive
semidefinite. Below `lo` the residual polynomial stays in `(0, 1)`, so an
inaccurate `lo` affects only effectiveness. `hi` is stability-critical: above
it the polynomial grows without bound. It is certified, not estimated:

- `cheb_bound='gershgorin'` (default) is the row-sum Gershgorin bound
  `max_i sum_j |H_ij|` (Saad 2003, Theorem 4.6), computed from the same
  prepared near-field blocks the recurrence applies, with a margin for
  floating-point summation (Higham 2002, Ch. 3 and 4).
- `cheb_bound='block_gershgorin'` also takes the minimum with the `6 x 6`
  block bound of Feingold & Varga (1962), Theorem 2. It is nearly exact for
  an isolated close pair and costs one `6 x 6` eigensolve per particle and one
  SVD per edge.

Do not replace `hi` by a Lanczos or power-iteration estimate. A Ritz value is
a lower bound on `lambda_max`; for some near-contact pair orientations a
fixed start vector misses the dominant mode, and a degree-24 polynomial then
amplifies that mode by many orders of magnitude. `min(certified, estimate)`
is not certified either.

**Polynomial.** With `theta = (hi + lo)/2` and `delta = (hi - lo)/2` the
recurrence uses `beta = (delta alpha / 2)^2` on every update, which gives the
second-kind residual polynomial

```text
r_m(t) = U_m((theta - t)/delta) / U_m(theta/delta).
```

Saad's Algorithm 12.1 differs only in its first update,
`beta_1 = (delta alpha_0)^2 / 2`, and gives the first-kind (minimax)
polynomial `T_m((theta - t)/delta) / T_m(theta/delta)`. Both are safe with a
certified `hi`: `|U_m| <= m + 1 < U_m(theta/delta)` on `[-1, 1]`, so
`|r_m| < 1` on `[lo, hi]` and `0 < r_m < 1` below `lo`. They differ in where
the error sits. Near-contact pairs make `hi/lo` between `1e3` and `1e7`, and
at degree 24 no polynomial is accurate over such an interval. The first-kind
polynomial equioscillates at `1/T_m(theta/delta)` across the whole interval
(0.95 for `hi/lo = 2e4`), which spreads most of the preconditioned spectrum
over `(0, 2)`. The second-kind polynomial stays below 0.09 on the central 90%
of the interval and reaches its bound only at the two ends, so most of the
spectrum stays clustered at 1 and only the modes near `lo` are left to GMRES.
Both identities are checked exactly in `tests/sd_preconditioners_test.py`.

**Limitations.** A fixed polynomial cannot resolve modes far below the bulk
of the spectrum:

- *Overlapping pairs.* A pair that takes the resistance of the smallest
  tabulated gap (`1e-8` in float64) makes `hi/lo` so large that `cheb` can
  fail to converge. The failure is reported, never accepted. Raise
  `JAX_MD_SD_MIN_GAP` or use `jacobi` or `cg` for such configurations.
- *Gels and aggregates.* Rigid motions of whole clusters give many small
  eigenvalues. `cg` then needs far fewer outer iterations than `cheb`.

### `ic0` and `ic0_sparse`: incomplete Cholesky

Following Fiore & Swan (2019), Sec. 2.1, the truncated matrix
`S_close = Z + Rnf(r < r_p)` is reordered by reverse Cuthill–McKee and
factored by incomplete Cholesky with zero fill, `Q S_close Q^T ~ L L^T`.
Applying the inverse takes a permutation, a forward and a backward
triangular solve, and the inverse permutation.

**Relaxation.** Incomplete Cholesky can meet a nonpositive pivot even for a
positive definite matrix, and it does on dense hard-sphere configurations.
The factorisation is then repeated on `S_close + c Z` with `c = 1, 2, 4, ...`,
as the reference FSD code does with its `ichol_relaxer`.
`Ic0Preconditioner.relaxed` reports the multiple `c` that was needed. A
large shift makes the factor less representative of the resistance; it never
changes the physical operator.

**`ic0`** builds and applies the factor on the host through
`jax.pure_callback`. Every application crosses the host boundary, so it is
meant for diagnostics and as a reference for `ic0_sparse`.

**`ic0_sparse`** assembles, orders and factors on the host in one callback
per configuration ([sd_ic0.py](sd_ic0.py)) and packs the factor into
fixed-width device arrays. The same factor serves the main and the
implicit-drift solves. The triangular sweeps run on the device but are
sequential, so on a GPU one application is much slower than a `cheb`
application. `ic0_max_neighbors` (default 32 particle blocks) bounds the row
width; overflow raises instead of dropping entries. On CUDA the host callback
needs the CPU backend: leave `JAX_PLATFORMS` unset, or include `cpu` in it
(for example `JAX_PLATFORMS=cuda,cpu`). The factor is detached from
differentiation; derivatives come from the implicit solve of the physical
system.

### `cg`: inner conjugate gradients

`cg` solves `S_close q = r` approximately by conjugate gradients from zero on
every application ([sd_inner_cg.py](sd_inner_cg.py)), with the close-pair
blocks built on the device from the prepared near-field pairs
(`sd_nearfield.close_pair_blocks_FU`) and reused across the main and drift
solves. The inner tolerance `inner_cg_tol` (default `1e-3`) and budget
`inner_cg_maxiter` (default `10 * 6N`) control the cost and quality of one
application; they are independent of the outer tolerance.

A tolerance-stopped CG iteration depends on its right-hand side, so it is not
a fixed linear map. Flexible GMRES stores each preconditioned vector as
returned and remains valid. The adjoint solve uses the same symmetric
approximate block inverse; it does not differentiate the inner iteration.

CG spends more effort on difficult right-hand sides and less on easy ones.
On gels, aggregates and networks this needs far fewer outer iterations than
`cheb`, at a higher cost per iteration.

After stopping, CG checks its explicit residual. An application can end in
two ways other than success:

- **Breakdown** (`krylov_inner_failures`): nonpositive curvature or a
  nonfinite result. The model operator is then not symmetric positive
  definite, which the method assumes (Fiore & Swan 2019, Sec. 2). A recorded
  breakdown prevents the convergence verdict from passing even if the outer
  physical residual passes, and the Brownian step then rejects the update.
- **Tolerance miss** (`krylov_inner_tolerance_misses`): the iteration ran
  cleanly but its explicit residual ended above `inner_cg_tol`, because the
  budget ran out or, in float32, because the recurrence residual met the
  target while the explicit one did not. A miss does not affect the verdict.
  The solution is accepted on the physical residual alone, so an inexact
  inner solve can cost outer iterations but cannot make an accepted solution
  wrong. Many misses mean that the inner tolerance or budget is not doing
  what was asked.

## Accuracy

**Residual is not solution error.** The stopping test is on the relative
physical residual `||b - A x|| / ||b||`. It does not bound the error in the
velocities, stresslets or thermal drift, which ill-conditioning can amplify.
On contact-rich configurations a residual just below the default `1e-3` can
leave velocity errors of tens of per cent. Choose `gmres_tol` from the
convergence of the observables that matter.

**Stopping inside a restart cycle.** `gmres_solve_method='batched'` (default)
completes every restart cycle and so usually lands far below `gmres_tol`;
`'incremental'` leaves the cycle once the residual estimate meets the target.
The reference FSD code stops on a left-preconditioned residual, so equal
nominal tolerances do not imply equal accuracy.

**Lubrication regularisation is part of the model.** `JAX_MD_SD_MIN_GAP`
(set before importing `jax_md.hydro`) raises the smallest surface gap, in
units of `a`, at which the resistance is evaluated; the value is rounded up to
an available table row. It changes the physical resistance and its Brownian
covariance, unlike a preconditioner. Hold it fixed when comparing
preconditioners.

## Choosing a preconditioner

- Keep `cheb` as the general-purpose default.
- Use `cg` for gels, aggregates and contact networks, and for configurations
  with overlapping pairs; confirm the total time on the target hardware.
- Use `jacobi` and `diag` as inexpensive baselines.
- Use `ic0` for diagnostics; judge `ic0_sparse` by total time including its
  host setup.
- When comparing choices, use identical configurations, noise draws,
  precision, regularisation and stopping criteria, and compare observables,
  not only iteration counts.

## Interface

```text
sd_saddle: physical operator A, right-hand side, configuration preparation
    -> sd_preconditioners.build(name, ...): approximate inverse C
    -> sd_krylov.solve(A, b, M=C): FGMRES, residual control, implicit derivatives
```

`sd_preconditioners.build` takes the physical `B` and `B^T` as callbacks and
evaluates only the near-field callbacks the selected method needs. It returns
a `PreparedPreconditioner` with `is_fixed_linear`, an optional `with_stats`
(inner iteration count, breakdown and tolerance miss), and optional `transpose_apply` /
`transpose_with_stats` for the adjoint solve.

`sd_preconditioners.prepare_data` attaches the close-pair blocks (`cg`) or the
factor (`ic0_sparse`) to the `cg_data` / `ic0_factor` fields of
`PreparedNearField`, so one prepared object serves the main and the drift
solves. The physical near-field kernels never read these fields. Discard the
prepared object after any change of positions, box or preconditioner
parameters.

### Selecting `cg`

Pass these options to `build_saddle_solve` or `build_sd_brownian_step`:

```python
preconditioner='cg',
gmres_solve_method='incremental',
inner_cg_tol=1e-3,
inner_cg_maxiter=300,   # default 10 * (6 N)
gmres_tol=1e-5,
gmres_restart=50,
gmres_maxiter=20,
```

With `gmres_solve_method='batched'` every restart cycle runs all
`gmres_restart` steps, each with its own inner solve; `'incremental'` stops at
the requested tolerance and is the cheaper choice for `cg`.

### Diagnostics

Every solve reports `krylov_status`, `krylov_converged`,
`krylov_physical_converged`, `krylov_cycles`, `krylov_outer_iterations`,
`krylov_inner_iterations`, `krylov_inner_failures`,
`krylov_inner_tolerance_misses`, `krylov_residual_norm` and `krylov_rhs_norm`.
The implicit drift reports the same fields prefixed `response_` and
`tangent_`, and the Brownian step adds a `drift_` prefix. `krylov_status` is 0
on success, 1 on finite non-convergence and -1 for a nonfinite residual.
`gmres_info` is 0 unless the residual is nonfinite; it is not a convergence
flag. Check the main and drift `converged` verdicts with
`return_residual=True`.

Derivatives solve the physical linear system again (the adjoint solve); they
do not differentiate the stopping decisions. A failed adjoint solve returns
NaN, because its diagnostics cannot reach the caller.

## Source map

- [sd_saddle.py](sd_saddle.py): physical saddle operator, right-hand side and
  configuration preparation.
- [sd_preconditioners.py](sd_preconditioners.py): `sphere_drag`, `build`,
  `prepare_data`, the block apply and the Chebyshev polynomial.
- [sd_nearfield.py](sd_nearfield.py): prepared near-field blocks, the
  certified bounds, and `close_pair_blocks_FU`.
- [sd_inner_cg.py](sd_inner_cg.py): residual-checked inner CG.
- [sd_ic0.py](sd_ic0.py): sparse IC(0) setup and device triangular solves.
- [sd_preconditioners_host.py](sd_preconditioners_host.py): host assembly,
  RCM ordering and relaxed IC(0).
- [sd_fgmres.py](sd_fgmres.py): flexible GMRES.
- [sd_krylov.py](sd_krylov.py): solver entry point with implicit derivatives.
- [sd_solver_diagnostics.py](sd_solver_diagnostics.py): residual-based
  verdicts.

## References

- A. M. Fiore and J. W. Swan, Fast Stokesian dynamics, J. Fluid Mech. 878,
  544–597 (2019).
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM
  (2003).
- D. G. Feingold and R. S. Varga, Block diagonally dominant matrices and
  generalizations of the Gerschgorin circle theorem, Pacific J. Math. 12,
  1241–1250 (1962).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
  SIAM (2002).
