"""Analytic pair sampling of the monodisperse lubrication Brownian force.

Fiore & Swan (2019), Eqs. (4.9)-(4.10): independent pair forces with
covariance R_pair sum to a force with covariance R_nf. Equal-sphere symmetry
reduces each 12-dimensional pair to four longitudinal scalar modes and two
transverse 2x2 blocks (each repeated in the transverse plane). No iterative
square root, dense pair factorization, or choice of tangent frame is needed.
"""

import jax.numpy as jnp
from jax import ops


def _sqrt_2x2(a, b, c):
  """Symmetric square root of the PSD block [[a,b],[b,c]].

  Scale before forming the determinant to protect physical-unit extremes.
  The zero block maps exactly to zero. Only roundoff-negative determinants
  are clamped; a materially indefinite block produces NaNs.
  """
  scale = jnp.maximum(jnp.maximum(jnp.abs(a), jnp.abs(c)), jnp.abs(b))
  scale = jnp.where(scale > 0, scale, 1.0)
  aa, bb, cc = a / scale, b / scale, c / scale
  determinant = aa * cc - bb * bb
  allowance = 16 * jnp.finfo(a.dtype).eps
  valid = (aa >= -allowance) & (cc >= -allowance)
  valid = valid & (determinant >= -allowance)
  s = jnp.sqrt(jnp.maximum(determinant, 0.0))
  trace = jnp.maximum(aa + cc + 2 * s, 0.0)
  divisor = jnp.sqrt(jnp.where(trace > 0, trace, 1.0))
  factor = jnp.where(valid, jnp.sqrt(scale) / divisor, jnp.nan)
  return (aa + s) * factor, bb * factor, (cc + s) * factor


def pair_sqrt_coefficients(scalars):
  """Factor dimensional FU scalars, in the table's first-ten-column order.

  U+ couples to Omega-; U- couples to Omega+. In each sector the transverse
  torque is rotated by n cross Omega, leaving a symmetric scalar 2x2 block.
  The returned (..., 2, 5) coefficients are [long_U, long_Omega, A, B, C],
  with sector order (U+, Omega-), (U-, Omega+).
  """
  xa11, xa12, ya11, ya12, yb11, yb12, xc11, xc12, yc11, yc12 = (
      scalars[..., i] for i in range(10))
  sectors = []
  for sign in (1, -1):
    a, b, c = _sqrt_2x2(
        ya11 + sign * ya12, yb11 + sign * yb12,
        yc11 - sign * yc12)
    # These sums are nonnegative for the tabulated pair resistance. Do not
    # silently repair a negative longitudinal eigenvalue.
    longitudinal_u = jnp.sqrt(xa11 + sign * xa12)
    longitudinal_w = jnp.sqrt(xc11 - sign * xc12)
    sectors.append(jnp.stack([longitudinal_u, longitudinal_w, a, b, c], -1))
  return jnp.stack(sectors, axis=-2)


def pair_force_from_noise(rhat, coefficients, noise):
  """Apply a pair covariance factor to (..., 4, 3) independent unit noise.

  Returns (..., 12) packed [F_i, L_i, F_j, L_j]. The four input vectors are
  the independent (U+, Omega-, U-, Omega+) modes. Cross products perform
  the transverse rotations without a discontinuous tangent-frame choice.
  """
  def sector(coeff, u, w):
    u_parallel = jnp.sum(u * rhat, axis=-1)[..., None] * rhat
    w_parallel = jnp.sum(w * rhat, axis=-1)[..., None] * rhat
    lu, lw, a, b, c = (coeff[..., i, None] for i in range(5))
    force = (lu * u_parallel + a * (u - u_parallel)
             + b * jnp.cross(rhat, w))
    torque = (lw * w_parallel + c * (w - w_parallel)
              - b * jnp.cross(rhat, u))
    return force, torque

  fp, lm = sector(coefficients[..., 0, :], noise[..., 0, :], noise[..., 1, :])
  fm, lp = sector(coefficients[..., 1, :], noise[..., 2, :], noise[..., 3, :])
  return jnp.concatenate([fp + fm, lp + lm, fp - fm, lp - lm], -1) / jnp.sqrt(2.0)


def apply_pair_noise(prepared, coefficients, noise):
  """Sum independent unordered-pair forces to obtain covariance R_nf.

  Prepared buffers pack unordered pairs, so every physical pair contributes
  exactly once.
  Padded edges have zero factors, and isolated particles receive exact zeros.
  """
  pair_force = pair_force_from_noise(prepared.pair_rhat, coefficients, noise)
  n = prepared.self_blocks.shape[0]
  return (ops.segment_sum(pair_force[..., :6], prepared.pair_receivers, n)
          + ops.segment_sum(pair_force[..., 6:], prepared.pair_senders, n))
