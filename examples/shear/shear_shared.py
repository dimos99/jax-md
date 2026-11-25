"""Shared utility helpers for shear example scripts."""

import argparse
from decimal import Decimal
from decimal import InvalidOperation

import jax.numpy as jnp


def parse_int_like(value: str) -> int:
  """Parses integer-like CLI values, including scientific notation."""
  s = str(value).strip()
  try:
    return int(s, 10)
  except ValueError:
    pass
  try:
    d = Decimal(s)
  except InvalidOperation as err:
    raise argparse.ArgumentTypeError(
      f'Expected integer value, got {value!r}.'
    ) from err
  if not d.is_finite():
    raise argparse.ArgumentTypeError(
      f'Expected finite integer value, got {value!r}.'
    )
  integral = d.to_integral_value()
  if d != integral:
    raise argparse.ArgumentTypeError(
      f'Expected integer value, got {value!r}.'
    )
  return int(integral)


def wrap_neighbor_energy(
  energy_neighbor_fn,
  *,
  energy_all_pairs_fn=None,
  missing_neighbor_error='Missing required neighbor list for pair-interaction force evaluation.',
):
  """Wraps neighbor-list energy with optional all-pairs fallback."""
  def _wrapped(R, interaction_neighbor=None, **kwargs):
    if interaction_neighbor is None:
      if energy_all_pairs_fn is not None:
        return energy_all_pairs_fn(R, **kwargs)
      raise ValueError(missing_neighbor_error)
    return energy_neighbor_fn(R, neighbor=interaction_neighbor, **kwargs)
  return _wrapped


