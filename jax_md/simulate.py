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

"""Code to simulate systems in various statistical ensembles.

  This file contains a number of different methods that can be used to
  simulate systems in a variety of ensembles.

  In general, simulation code follows the same overall structure as optimizers
  in JAX. Simulations are tuples of two functions:

    init_fn:
      Function that initializes the  state of a system. Should take
      positions as an ndarray of shape `[n, output_dimension]`. Returns a state
      which will be a namedtuple.
    apply_fn:
      Function that takes a state and produces a new state after one
      step of optimization.

  One question that we need to think about is whether the simulations should
  also return a function that computes the invariant for that ensemble. This
  can be used for testing purposes, but is not often used otherwise.
"""

from collections import namedtuple

from typing import Any, Callable, TypeVar, Union, Tuple, Dict, Optional, Sequence

import functools

import jax
import numpy as np

from jax import grad
from jax import jit
from jax import random
from jax import debug
import jax.numpy as jnp
from jax import lax
from jax.tree_util import tree_map, tree_reduce, tree_flatten, tree_unflatten

from jax_md import quantity
from jax_md import util
from jax_md import space
from jax_md import dataclasses
from jax_md import partition
from jax_md import smap
from jax_md.hydro import rpy as hydro_rpy
from jax_md.hydro import sd_brownian as hydro_sd

static_cast = util.static_cast


# Types


Array = util.Array
f32 = util.f32
f64 = util.f64

Box = space.Box

ShiftFn = space.ShiftFn

T = TypeVar('T')
InitFn = Callable[..., T]
ApplyFn = Callable[[T], T]
Simulator = Tuple[InitFn, ApplyFn]


"""Dispatch By State Code.

JAX MD allows for simulations to be extensible using a dispatch strategy where
functions are dispatched to specific cases based on the type of state provided.
In particular, we make decisions about which function to call based on the type
of the position argument. For those familiar with C / C++, our dispatch code is
essentially function overloading based on the type of the positions.

If you are interested in setting up a simulation using a different type of
system you can do so in a relatively light weight manner by introducing a new
type for storing the state that is compatible with the JAX PyTree system
(we usually choose a dataclass) and then overriding the functions below.

These extensions allow a range of simulations to be run by just changing the
type of the position argument. There are essentially two types of functions to
be overloaded. Functions that compute physical quantities, such as the kinetic
energy, and functions that evolve a state according to the Suzuki-Trotter
decomposition. Specifically, one might want to override the position step,
momentum step for deterministic and stochastic simulations or the
`stochastic_step` for stochastic simulations (e.g Langevin).
"""


class dispatch_by_state:
  """Wrap a function and dispatch based on the type of positions."""
  def __init__(self, fn):
    self._fn = fn
    self._registry = {}

  def __call__(self, state, *args, **kwargs):
    if type(state.position) in self._registry:
      return self._registry[type(state.position)](state, *args, **kwargs)
    return self._fn(state, *args, **kwargs)

  def register(self, oftype):
    def register_fn(fn):
      self._registry[oftype] = fn
    return register_fn


@dispatch_by_state
def canonicalize_mass(state: T) -> T:
  """Reshape mass vector for broadcasting with positions."""
  def canonicalize_fn(mass):
    if isinstance(mass, float):
      return mass
    if mass.ndim == 2 and mass.shape[1] == 1:
      return mass
    elif mass.ndim == 1:
      return jnp.reshape(mass, (mass.shape[0], 1))
    elif mass.ndim == 0:
      return mass
    msg = (
      'Expected mass to be either a floating point number or a one-dimensional'
      'ndarray. Found {}.'.format(mass)
    )
    raise ValueError(msg)
  return state.set(mass=tree_map(canonicalize_fn, state.mass))

@dispatch_by_state
def canonicalize_mobility(state: T) -> T:
  """Reshape mobility vector for broadcasting with positions."""
  def canonicalize_fn(mobility):
    if isinstance(mobility, float):
      return mobility
    if mobility.ndim == 2 and mobility.shape[1] == 1:
      return mobility
    elif mobility.ndim == 1:
      return jnp.reshape(mobility, (mobility.shape[0], 1))
    elif mobility.ndim == 0:
      return mobility
    msg = (
      'Expected mobility to be either a floating point number or a one-dimensional'
      'ndarray. Found {}.'.format(mobility)
    )
    raise ValueError(msg)
  return state.set(mobility=tree_map(canonicalize_fn, state.mobility))


@dispatch_by_state
def initialize_momenta(state: T, key: Array, kT: float) -> T:
  """Initialize momenta with the Maxwell-Boltzmann distribution."""
  R, mass = state.position, state.mass

  R, treedef = tree_flatten(R)
  mass, _ = tree_flatten(mass)
  keys = random.split(key, len(R))

  def initialize_fn(k, r, m):
    p = jnp.sqrt(m * kT) * random.normal(k, r.shape, dtype=r.dtype)
    # If simulating more than one particle, center the momentum.
    if r.shape[0] > 1:
      p = p - jnp.mean(p, axis=0, keepdims=True)
    return p

  P = [initialize_fn(k, r, m) for k, r, m in zip(keys, R, mass)]

  return state.set(momentum=tree_unflatten(treedef, P))


@dispatch_by_state
def momentum_step(state: T, dt: float) -> T:
  """Apply a single step of the time evolution operator for momenta."""
  assert hasattr(state, 'momentum')
  new_momentum = tree_map(lambda p, f: p + dt * f,
                          state.momentum,
                          state.force)
  return state.set(momentum=new_momentum)


@dispatch_by_state
def position_step(state: T, shift_fn: Callable, dt: float, **kwargs) -> T:
  """Apply a single step of the time evolution operator for positions."""
  if isinstance(shift_fn, Callable):
    shift_fn = tree_map(lambda r: shift_fn, state.position)
  new_position = tree_map(lambda s_fn, r, p, m: s_fn(r, dt * p / m, **kwargs),
                          shift_fn,
                          state.position,
                          state.momentum,
                          state.mass)
  return state.set(position=new_position)


@dispatch_by_state
def kinetic_energy(state: T) -> Array:
  """Compute the kinetic energy of a state."""
  return quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)


@dispatch_by_state
def temperature(state: T) -> Array:
  """Compute the temperature of a state."""
  return quantity.temperature(momentum=state.momentum, mass=state.mass)


"""Deterministic Simulations

JAX MD includes integrators for deterministic simulations of the NVE, NVT, and
NPT ensembles. For a qualitative description of statistical physics ensembles
see the wikipedia article here:
en.wikipedia.org/wiki/Statistical_ensemble_(mathematical_physics)

Integrators are based direct translation method outlined in the paper,

"A Liouville-operator derived measure-preserving integrator for molecular
dynamics simulations in the isothermal–isobaric ensemble"

M. E. Tuckerman, J. Alejandre, R. López-Rendón, A. L Jochim, and G. J. Martyna
J. Phys. A: Math. Gen. 39 5629 (2006)

As such, we define several primitives that are generically useful in describing
simulations of this type. Namely, the velocity-Verlet integration step that is
used in the NVE and NVT simulations. We also define a general Nose-Hoover chain
primitive that is used to couple components of the system to a chain that
regulates the temperature. These primitives can be combined to construct more
interesting simulations that involve e.g. temperature gradients.
"""


def velocity_verlet(force_fn: Callable[..., Array],
                    shift_fn: ShiftFn,
                    dt: float,
                    state: T,
                    **kwargs) -> T:
  """Apply a single step of velocity Verlet integration to a state."""
  dt = f32(dt)
  dt_2 = f32(dt / 2)

  state = momentum_step(state, dt_2)
  state = position_step(state, shift_fn, dt, **kwargs)
  state = state.set(force=force_fn(state.position, **kwargs))
  state = momentum_step(state, dt_2)

  return state


# Constant Energy Simulations


@dataclasses.dataclass
class NVEState:
  """A struct containing the state of an NVE simulation.

  This tuple stores the state of a simulation that samples from the
  microcanonical ensemble in which the (N)umber of particles, the (V)olume, and
  the (E)nergy of the system are held fixed.

  Attributes:
    position: An ndarray of shape `[n, spatial_dimension]` storing the position
      of particles.
    momentum: An ndarray of shape `[n, spatial_dimension]` storing the momentum
      of particles.
    force: An ndarray of shape `[n, spatial_dimension]` storing the force
      acting on particles from the previous step.
    mass: A float or an ndarray of shape `[n]` containing the masses of the
      particles.
  """
  position: Array
  momentum: Array
  force: Array
  mass: Array

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass


# pylint: disable=invalid-name
def nve(energy_or_force_fn, shift_fn, dt=1e-3, **sim_kwargs):
  """Simulates a system in the NVE ensemble.

  Samples from the microcanonical ensemble in which the number of particles
  (N), the system volume (V), and the energy (E) are held constant. We use a
  standard velocity Verlet integration scheme.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
  Returns:
    See above.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)

  @jit
  def init_fn(key, R, kT, mass=f32(1.0), **kwargs):
    force = force_fn(R, **kwargs)
    state = NVEState(R, None, force, mass)
    state = canonicalize_mass(state)
    return initialize_momenta(state, key, kT)

  @jit
  def step_fn(state, **kwargs):
    _dt = kwargs.pop('dt', dt)
    return velocity_verlet(force_fn, shift_fn, _dt, state, **kwargs)

  return init_fn, step_fn


# Constant Temperature Simulations


# Suzuki-Yoshida weights for integrators of different order.
# These are copied from OpenMM at
# https://github.com/openmm/openmm/blob/master/openmmapi/src/NoseHooverChain.cpp


SUZUKI_YOSHIDA_WEIGHTS = {
    1: [1],
    3: [0.828981543588751, -0.657963087177502, 0.828981543588751],
    5: [0.2967324292201065, 0.2967324292201065, -0.186929716880426,
        0.2967324292201065, 0.2967324292201065],
    7: [0.784513610477560, 0.235573213359357, -1.17767998417887,
        1.31518632068391, -1.17767998417887, 0.235573213359357,
        0.784513610477560]
}


@dataclasses.dataclass
class NoseHooverChain:
  """State information for a Nose-Hoover chain.

  Attributes:
    position: An ndarray of shape `[chain_length]` that stores the position of
      the chain.
    momentum: An ndarray of shape `[chain_length]` that stores the momentum of
      the chain.
    mass: An ndarray of shape `[chain_length]` that stores the mass of the
      chain.
    tau: The desired period of oscillation for the chain. Longer periods result
      is better stability but worse temperature control.
    kinetic_energy: A float that stores the current kinetic energy of the
      system that the chain is coupled to.
    degrees_of_freedom: An integer specifying the number of degrees of freedom
      that the chain is coupled to.
  """
  position: Array
  momentum: Array
  mass: Array
  tau: Array
  kinetic_energy: Array
  degrees_of_freedom: int=dataclasses.static_field()


@dataclasses.dataclass
class NoseHooverChainFns:
  initialize: Callable
  half_step: Callable
  update_mass: Callable


def nose_hoover_chain(dt: float,
                      chain_length: int,
                      chain_steps: int,
                      sy_steps: int,
                      tau: float
                      ) -> NoseHooverChainFns:
  """Helper function to simulate a Nose-Hoover Chain coupled to a system.

  This function is used in simulations that sample from thermal ensembles by
  coupling the system to one, or more, Nose-Hoover chains. We use the direct
  translation method outlined in Martyna et al. [#martyna92]_ and the
  Nose-Hoover chains are updated using two half steps: one at the beginning of
  a simulation step and one at the end. The masses of the Nose-Hoover chains
  are updated automatically to enforce a specific period of oscillation, `tau`.
  Larger values of `tau` will yield systems that reach the target temperature
  more slowly but are also more stable.

  As described in Martyna et al. [#martyna92]_, the Nose-Hoover chain often
  evolves on a faster timescale than the rest of the simulation. Therefore, it
  sometimes necessary
  to integrate the chain over several substeps for each step of MD. To do this
  we follow the Suzuki-Yoshida scheme. Specifically, we subdivide our chain
  simulation into :math:`n_c` substeps. These substeps are further subdivided
  into :math:`n_sy` steps. Each :math:`n_sy` step has length
  :math:`\\delta_i = \\Delta t w_i / n_c` where :math:`w_i` are constants such
  that :math:`\\sum_i w_i = 1`. See the table of Suzuki-Yoshida weights above
  for specific values. The number of substeps and the number of Suzuki-Yoshida
  steps are set using the `chain_steps` and `sy_steps` arguments.

  Consequently, the Nose-Hoover chains are described by three functions: an
  `init_fn` that initializes the state of the chain, a `half_step_fn` that
  updates the chain for one half-step, and an `update_chain_mass_fn` that
  updates the masses of the chain to enforce the correct period of oscillation.

  Note that a system can have many Nose-Hoover chains coupled to it to produce,
  for example, a temperature gradient. We also note that the NPT ensemble
  naturally features two chains: one that couples to the thermal degrees of
  freedom and one that couples to the barostat.

  Attributes:
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    chain_length: An integer specifying the number of particles in
      the Nose-Hoover chain.
    chain_steps: An integer specifying the number :math:`n_c` of outer substeps.
    sy_steps: An integer specifying the number of Suzuki-Yoshida steps. This
      must be either `1`, `3`, `5`, or `7`.
    tau: A floating point timescale over which temperature equilibration occurs.
      Measured in units of `dt`. The performance of the Nose-Hoover chain
      thermostat can be quite sensitive to this choice.
  Returns:
    A triple of functions that initialize the chain, do a half step of
    simulation, and update the chain masses respectively.
  """

  def init_fn(degrees_of_freedom, KE, kT):
    xi = jnp.zeros(chain_length, KE.dtype)
    p_xi = jnp.zeros(chain_length, KE.dtype)

    Q = kT * tau ** f32(2) * jnp.ones(chain_length, dtype=f32)
    Q = Q.at[0].multiply(degrees_of_freedom)
    return NoseHooverChain(xi, p_xi, Q, tau, KE, degrees_of_freedom)

  def substep_fn(delta, P, state, kT):
    """Apply a single update to the chain parameters and rescales velocity."""
    xi, p_xi, Q, _tau, KE, DOF = dataclasses.astuple(state)

    delta_2 = delta   / f32(2.0)
    delta_4 = delta_2 / f32(2.0)
    delta_8 = delta_4 / f32(2.0)

    M = chain_length - 1

    G = (p_xi[M - 1] ** f32(2) / Q[M - 1] - kT)
    p_xi = p_xi.at[M].add(delta_4 * G)

    def backward_loop_fn(p_xi_new, m):
      G = p_xi[m - 1] ** 2 / Q[m - 1] - kT
      scale = jnp.exp(-delta_8 * p_xi_new / Q[m + 1])
      p_xi_new = scale * (scale * p_xi[m] + delta_4 * G)
      return p_xi_new, p_xi_new
    idx = jnp.arange(M - 1, 0, -1)
    _, p_xi_update = lax.scan(backward_loop_fn, p_xi[M], idx, unroll=2)
    p_xi = p_xi.at[idx].set(p_xi_update)

    G = f32(2.0) * KE - DOF * kT
    scale = jnp.exp(-delta_8 * p_xi[1] / Q[1])
    p_xi = p_xi.at[0].set(scale * (scale * p_xi[0] + delta_4 * G))

    scale = jnp.exp(-delta_2 * p_xi[0] / Q[0])
    KE = KE * scale ** f32(2)
    P = tree_map(lambda p: p * scale, P)

    xi = xi + delta_2 * p_xi / Q

    G = f32(2) * KE - DOF * kT
    def forward_loop_fn(G, m):
      scale = jnp.exp(-delta_8 * p_xi[m + 1] / Q[m + 1])
      p_xi_update = scale * (scale * p_xi[m] + delta_4 * G)
      G = p_xi_update ** 2 / Q[m] - kT
      return G, p_xi_update
    idx = jnp.arange(M)
    G, p_xi_update = lax.scan(forward_loop_fn, G, idx, unroll=2)
    p_xi = p_xi.at[idx].set(p_xi_update)
    p_xi = p_xi.at[M].add(delta_4 * G)

    return P, NoseHooverChain(xi, p_xi, Q, _tau, KE, DOF), kT

  def half_step_chain_fn(P, state, kT):
    if chain_steps == 1 and sy_steps == 1:
      P, state, _ = substep_fn(dt, P, state, kT)
      return P, state

    delta = dt / chain_steps
    ws = jnp.array(SUZUKI_YOSHIDA_WEIGHTS[sy_steps])
    def body_fn(cs, i):
      d = f32(delta * ws[i % sy_steps])
      return substep_fn(d, *cs), 0
    P, state, _ = lax.scan(body_fn,
                           (P, state, kT),
                           jnp.arange(chain_steps * sy_steps))[0]
    return P, state

  def update_chain_mass_fn(state, kT):
    xi, p_xi, Q, _tau, KE, DOF = dataclasses.astuple(state)

    Q = kT * _tau ** f32(2) * jnp.ones(chain_length, dtype=f32)
    Q = Q.at[0].multiply(DOF)

    return NoseHooverChain(xi, p_xi, Q, _tau, KE, DOF)

  return NoseHooverChainFns(init_fn, half_step_chain_fn, update_chain_mass_fn)


def default_nhc_kwargs(tau: float, overrides: Dict) -> Dict:
  default_kwargs = {
      'chain_length': 3,
      'chain_steps': 2,
      'sy_steps': 3,
      'tau': tau
  }

  if overrides is None:
    return default_kwargs

  return {
      key: overrides.get(key, default_kwargs[key])
      for key in default_kwargs
  }


@dataclasses.dataclass
class NVTNoseHooverState:
  """State information for an NVT system with a Nose-Hoover chain thermostat.

  Attributes:
    position: The current position of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    momentum: The momentum of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    force: The current force on the particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    mass: The mass of the particles. Can either be a float or an ndarray
      of floats with shape `[n]`.
    chain: The variables describing the Nose-Hoover chain.
  """
  position: Array
  momentum: Array
  force: Array
  mass: Array
  chain: NoseHooverChain

  @property
  def velocity(self):
    return self.momentum / self.mass


def nvt_nose_hoover(energy_or_force_fn: Callable[..., Array],
                    shift_fn: ShiftFn,
                    dt: float,
                    kT: float,
                    chain_length: int=5,
                    chain_steps: int=2,
                    sy_steps: int=3,
                    tau: Optional[float]=None,
                    **sim_kwargs) -> Simulator:
  """Simulation in the NVT ensemble using a Nose Hoover Chain thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. We use a
  Nose Hoover Chain (NHC) thermostat described in [#martyna92]_ [#martyna98]_
  [#tuckerman]_. We follow the direct translation method outlined in
  Tuckerman et al. [#tuckerman]_ and the interested reader might want to look
  at that paper as a reference.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    chain_length: An integer specifying the number of particles in
      the Nose-Hoover chain.
    chain_steps: An integer specifying the number, :math:`n_c`, of outer
      substeps.
    sy_steps: An integer specifying the number of Suzuki-Yoshida steps. This
      must be either `1`, `3`, `5`, or `7`.
    tau: A floating point timescale over which temperature equilibration
      occurs. Measured in units of `dt`. The performance of the Nose-Hoover
      chain thermostat can be quite sensitive to this choice.
  Returns:
    See above.

  .. rubric:: References
  .. [#martyna92] Martyna, Glenn J., Michael L. Klein, and Mark Tuckerman.
    "Nose-Hoover chains: The canonical ensemble via continuous dynamics."
    The Journal of chemical physics 97, no. 4 (1992): 2635-2643.
  .. [#martyna98] Martyna, Glenn, Mark Tuckerman, Douglas J. Tobias, and Michael L. Klein.
    "Explicit reversible integrators for extended systems dynamics."
    Molecular Physics 87. (1998) 1117-1157.
  .. [#tuckerman] Tuckerman, Mark E., Jose Alejandre, Roberto Lopez-Rendon,
    Andrea L. Jochim, and Glenn J. Martyna.
    "A Liouville-operator derived measure-preserving integrator for molecular
    dynamics simulations in the isothermal-isobaric ensemble."
    Journal of Physics A: Mathematical and General 39, no. 19 (2006): 5629.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)
  dt_2 = f32(dt / 2)
  if tau is None:
    tau = dt * 100
  tau = f32(tau)

  thermostat = nose_hoover_chain(dt, chain_length, chain_steps, sy_steps, tau)

  @jit
  def init_fn(key, R, mass=f32(1.0), **kwargs):
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    dof = quantity.count_dof(R)

    state = NVTNoseHooverState(R, None, force_fn(R, **kwargs), mass, None)
    state = canonicalize_mass(state)
    state = initialize_momenta(state, key, _kT)
    KE = kinetic_energy(state)
    return state.set(chain=thermostat.initialize(dof, KE, _kT))

  @jit
  def apply_fn(state, **kwargs):
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    chain = state.chain

    chain = thermostat.update_mass(chain, _kT)

    p, chain = thermostat.half_step(state.momentum, chain, _kT)
    state = state.set(momentum=p)

    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)

    chain = chain.set(kinetic_energy=kinetic_energy(state))

    p, chain = thermostat.half_step(state.momentum, chain, _kT)
    state = state.set(momentum=p, chain=chain)

    return state
  return init_fn, apply_fn


def nvt_nose_hoover_invariant(energy_fn: Callable[..., Array],
                              state: NVTNoseHooverState,
                              kT: float,
                              **kwargs) -> float:
  """The conserved quantity for the NVT ensemble with a Nose-Hoover thermostat.

  This function is normally used for debugging the Nose-Hoover thermostat.

  Arguments:
    energy_fn: The energy function of the Nose-Hoover system.
    state: The current state of the system.
    kT: The current goal temperature of the system.

  Returns:
    The Hamiltonian of the extended NVT dynamics.
  """
  PE = energy_fn(state.position, **kwargs)
  KE = kinetic_energy(state)

  DOF = quantity.count_dof(state.position)
  E = PE + KE

  c = state.chain

  E += c.momentum[0] ** 2 / (2 * c.mass[0]) + DOF * kT * c.position[0]
  for r, p, m in zip(c.position[1:], c.momentum[1:], c.mass[1:]):
    E += p ** 2 / (2 * m) + kT * r
  return E


@dataclasses.dataclass
class NPTNoseHooverState:
  """State information for an NPT system with Nose-Hoover chain thermostats.

  Attributes:
    position: The current position of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    momentum: The velocity of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    force: The current force on the particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    mass: The mass of the particles. Can either be a float or an ndarray
      of floats with shape `[n]`.
    reference_box: A box used to measure relative changes to the simulation
      environment.
    box_position: A positional degree of freedom used to describe the current
      box. box_position is parameterized as `box_position = (1/d)log(V/V_0)`
      where `V` is the current volume, `V_0` is the reference volume, and `d`
      is the spatial dimension.
    box_velocity: A velocity degree of freedom for the box.
    box_mass: The mass assigned to the box.
    barostat: The variables describing the Nose-Hoover chain coupled to the
      barostat.
    thermostsat: The variables describing the Nose-Hoover chain coupled to the
      thermostat.
  """
  position: Array
  momentum: Array
  force: Array
  mass: Array

  reference_box: Box

  box_position: Array
  box_momentum: Array
  box_mass: Array

  barostat: NoseHooverChain
  thermostat: NoseHooverChain

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  @property
  def box(self) -> Array:
    """Get the current box from an NPT simulation."""
    dim = self.position.shape[1]
    ref = self.reference_box
    V_0 = quantity.volume(dim, ref)
    V = V_0 * jnp.exp(dim * self.box_position)
    return (V / V_0) ** (1 / dim) * ref


def _npt_box_info(state: NPTNoseHooverState
                  ) -> Tuple[float, Callable[[float], float]]:
  """Gets the current volume and a function to compute the box from volume."""
  dim = state.position.shape[1]
  ref = state.reference_box
  V_0 = quantity.volume(dim, ref)
  V = V_0 * jnp.exp(dim * state.box_position)
  return V, lambda V: (V / V_0) ** (1 / dim) * ref


def npt_box(state: NPTNoseHooverState) -> Box:
  """Get the current box from an NPT simulation."""
  dim = state.position.shape[1]
  ref = state.reference_box
  V_0 = quantity.volume(dim, ref)
  V = V_0 * jnp.exp(dim * state.box_position)
  return (V / V_0) ** (1 / dim) * ref


def npt_nose_hoover(energy_fn: Callable[..., Array],
                    shift_fn: ShiftFn,
                    dt: float,
                    pressure: float,
                    kT: float,
                    barostat_kwargs: Optional[Dict]=None,
                    thermostat_kwargs: Optional[Dict]=None) -> Simulator:
  """Simulation in the NPT ensemble using a pair of Nose Hoover Chains.

  Samples from the canonical ensemble in which the number of particles (N),
  the system pressure (P), and the temperature (T) are held constant.
  We use a pair of Nose Hoover Chains (NHC) described in
  [#martyna92]_ [#martyna98]_ [#tuckerman]_ coupled to the
  barostat and the thermostat respectively. We follow the direct translation
  method outlined in Tuckerman et al. [#tuckerman]_ and the interested reader
  might want to look at that paper as a reference.

  Args:
    energy_fn: A function that produces either an energy from a set of particle
      positions specified as an ndarray of shape `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`. Both
      `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    pressure: Floating point number specifying the target pressure. To update
      the pressure dynamically during a simulation one should pass `pressure`
      as a keyword argument to the step function.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    barostat_kwargs: A dictionary of keyword arguments passed to the barostat
      NHC. Any parameters not set are drawn from a relatively robust default
      set.
    thermostat_kwargs: A dictionary of keyword arguments passed to the
      thermostat NHC. Any parameters not set are drawn from a relatively robust
      default set.

  Returns:
    See above.

  """

  t = f32(dt)
  dt_2 = f32(dt / 2)

  force_fn = quantity.force(energy_fn)

  barostat_kwargs = default_nhc_kwargs(1000 * dt, barostat_kwargs)
  barostat = nose_hoover_chain(dt, **barostat_kwargs)

  thermostat_kwargs = default_nhc_kwargs(100 * dt, thermostat_kwargs)
  thermostat = nose_hoover_chain(dt, **thermostat_kwargs)

  def init_fn(key, R, box, mass=f32(1.0), **kwargs):
    N, dim = R.shape

    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    # The box position is defined via pos = (1 / d) log V / V_0.
    zero = jnp.zeros((), dtype=R.dtype)
    one = jnp.ones((), dtype=R.dtype)
    box_position = zero
    box_momentum = zero
    box_mass = dim * (N + 1) * kT * barostat_kwargs['tau'] ** 2 * one
    KE_box = quantity.kinetic_energy(momentum=box_momentum, mass=box_mass)

    if jnp.isscalar(box) or box.ndim == 0:
      # TODO(schsam): This is necessary because of JAX issue #5849.
      box = jnp.eye(R.shape[-1]) * box

    state = NPTNoseHooverState(
      R, None, force_fn(R, box=box, **kwargs),
      mass, box, box_position, box_momentum, box_mass,
      barostat.initialize(1, KE_box, _kT),
      None)  # pytype: disable=wrong-arg-count
    state = canonicalize_mass(state)
    state = initialize_momenta(state, key, _kT)
    KE = kinetic_energy(state)
    return state.set(
      thermostat=thermostat.initialize(quantity.count_dof(R), KE, _kT))

  def update_box_mass(state, kT):
    N, dim = state.position.shape
    dtype = state.position.dtype
    box_mass = jnp.array(dim * (N + 1) * kT * state.barostat.tau ** 2, dtype)
    return state.set(box_mass=box_mass)

  def box_force(alpha, vol, box_fn, position, momentum, mass, force, pressure,
                **kwargs):
    N, dim = position.shape

    def U(eps):
      return energy_fn(position, box=box_fn(vol), perturbation=(1 + eps),
                       **kwargs)

    dUdV = grad(U)
    KE2 = util.high_precision_sum(momentum ** 2 / mass)

    return alpha * KE2 - dUdV(0.0) - pressure * vol * dim

  def sinhx_x(x):
    """Taylor series for sinh(x) / x as x -> 0."""
    return (1 + x ** 2 / 6 + x ** 4 / 120 + x ** 6 / 5040 +
            x ** 8 / 362_880 + x ** 10 / 39_916_800)

  def exp_iL1(box, R, V, V_b, **kwargs):
    x = V_b * dt
    x_2 = x / 2
    sinhV = sinhx_x(x_2)  # jnp.sinh(x_2) / x_2
    return shift_fn(R, R * (jnp.exp(x) - 1) + dt * V * jnp.exp(x_2) * sinhV,
                    box=box, **kwargs)  # pytype: disable=wrong-keyword-args

  def exp_iL2(alpha, P, F, V_b):
    x = alpha * V_b * dt_2
    x_2 = x / 2
    sinhP = sinhx_x(x_2)  # jnp.sinh(x_2) / x_2
    return P * jnp.exp(-x) + dt_2 * F * sinhP * jnp.exp(-x_2)

  def inner_step(state, **kwargs):
    _pressure = kwargs.pop('pressure', pressure)

    R, P, M, F = state.position, state.momentum, state.mass, state.force
    R_b, P_b, M_b = state.box_position, state.box_momentum, state.box_mass

    N, dim = R.shape

    vol, box_fn = _npt_box_info(state)

    alpha = 1 + 1 / N
    G_e = box_force(alpha, vol, box_fn, R, P, M, F, _pressure, **kwargs)
    P_b = P_b + dt_2 * G_e
    P = exp_iL2(alpha, P, F, P_b / M_b)

    R_b = R_b + P_b / M_b * dt
    state = state.set( box_position=R_b)

    vol, box_fn = _npt_box_info(state)

    box = box_fn(vol)
    R = exp_iL1(box, R, P / M, P_b / M_b)
    F = force_fn(R, box=box, **kwargs)

    P = exp_iL2(alpha, P, F, P_b / M_b)
    G_e = box_force(alpha, vol, box_fn, R, P, M, F, _pressure, **kwargs)
    P_b = P_b + dt_2 * G_e

    return state.set(position=R, momentum=P, mass=M, force=F,
                     box_position=R_b, box_momentum=P_b, box_mass=M_b)

  def apply_fn(state, **kwargs):
    S = state
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    bc = barostat.update_mass(S.barostat, _kT)
    tc = thermostat.update_mass(S.thermostat, _kT)
    S = update_box_mass(S, _kT)

    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)
    P, tc = thermostat.half_step(S.momentum, tc, _kT)

    S = S.set(momentum=P, box_momentum=P_b)
    S = inner_step(S, **kwargs)

    KE = quantity.kinetic_energy(momentum=S.momentum, mass=S.mass)
    tc = tc.set(kinetic_energy=KE)

    KE_box = quantity.kinetic_energy(momentum=S.box_momentum, mass=S.box_mass)
    bc = bc.set(kinetic_energy=KE_box)

    P, tc = thermostat.half_step(S.momentum, tc, _kT)
    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)

    S = S.set(thermostat=tc, barostat=bc, momentum=P, box_momentum=P_b)

    return S
  return init_fn, apply_fn


def npt_nose_hoover_invariant(energy_fn: Callable[..., Array],
                              state: NPTNoseHooverState,
                              pressure: float,
                              kT: float,
                              **kwargs) -> float:
  """The conserved quantity for the NPT ensemble with a Nose-Hoover thermostat.

  This function is normally used for debugging the NPT simulation.

  Arguments:
    energy_fn: The energy function of the system.
    state: The current state of the system.
    pressure: The current goal pressure of the system.
    kT: The current goal temperature of the system.

  Returns:
    The Hamiltonian of the extended NPT dynamics.
  """
  volume, box_fn = _npt_box_info(state)
  PE = energy_fn(state.position, box=box_fn(volume), **kwargs)
  KE = kinetic_energy(state)

  DOF = state.position.size
  E = PE + KE

  c = state.thermostat
  E += c.momentum[0] ** 2 / (2 * c.mass[0]) + DOF * kT * c.position[0]
  for r, p, m in zip(c.position[1:], c.momentum[1:], c.mass[1:]):
    E += p ** 2 / (2 * m) + kT * r

  c = state.barostat
  for r, p, m in zip(c.position, c.momentum, c.mass):
    E += p ** 2 / (2 * m) + kT * r

  E += pressure * volume
  E += state.box_momentum ** 2 / (2 * state.box_mass)

  return E


"""Stochastic Simulations

JAX MD includes integrators for stochastic simulations of Langevin dynamics and
Brownian motion for systems in the NVT ensemble with a solvent.
"""


@dataclasses.dataclass
class Normal:
  """A simple normal distribution."""
  mean: jnp.ndarray
  var: jnp.ndarray

  def sample(self, key):
    mu, sigma = self.mean, jnp.sqrt(self.var)
    return mu + sigma * random.normal(key, mu.shape ,dtype=mu.dtype)

  def log_prob(self, x):
    return (-0.5 * jnp.log(2 * jnp.pi * self.var) -
            1 / (2 * self.var) * (x - self.mean)**2)


@dataclasses.dataclass
class NVTLangevinState:
  """A struct containing state information for the Langevin thermostat.

  Attributes:
    position: The current position of the particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    momentum: The momentum of particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    force: The (non-stochastic) force on particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    mass: The mass of particles. Will either be a float or an ndarray of floats
      with shape `[n]`.
    rng: The current state of the random number generator.
  """
  position: Array
  momentum: Array
  force: Array
  mass: Array
  rng: Array

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass


@dispatch_by_state
def stochastic_step(state: NVTLangevinState, dt:float, kT: float, gamma: float):
  """A single stochastic step (the `O` step)."""
  c1 = jnp.exp(-gamma * dt)
  c2 = jnp.sqrt(kT * (1 - c1**2))
  momentum_dist = Normal(c1 * state.momentum, c2**2 * state.mass)
  key, split = random.split(state.rng)
  return state.set(momentum=momentum_dist.sample(split), rng=key)


def nvt_langevin(energy_or_force_fn: Callable[..., Array],
                 shift_fn: ShiftFn,
                 dt: float,
                 kT: float,
                 gamma: float=0.1,
                 center_velocity: bool=True,
                 **sim_kwargs) -> Simulator:
  """Simulation in the NVT ensemble using the BAOAB Langevin thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. Langevin
  dynamics are stochastic and it is supposed that the system is interacting
  with fictitious microscopic degrees of freedom. An example of this would be
  large particles in a solvent such as water. Thus, Langevin dynamics are a
  stochastic ODE described by a friction coefficient and noise of a given
  covariance.

  Our implementation follows the paper [#davidcheck] by Davidchack, Ouldridge,
  and Tretyakov.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`. Both
      `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    gamma: A float specifying the friction coefficient between the particles
      and the solvent.
    center_velocity: A boolean specifying whether or not the center of mass
      position should be subtracted.
  Returns:
    See above.

  .. rubric:: References
  .. [#carlon] R. L. Davidchack, T. E. Ouldridge, and M. V. Tretyakov.
    "New Langevin and gradient thermostats for rigid body dynamics."
    The Journal of Chemical Physics 142, 144114 (2015)
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)

  @jit
  def init_fn(key, R, mass=f32(1.0), **kwargs):
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    force = force_fn(R, **kwargs)
    state = NVTLangevinState(R, None, force, mass, key)
    state = canonicalize_mass(state)
    return initialize_momenta(state, split, _kT)

  @jit
  def step_fn(state, **kwargs):
    _dt = kwargs.pop('dt', dt)
    _kT = kwargs.pop('kT', kT)
    dt_2 = _dt / 2

    state = momentum_step(state, dt_2)
    state = position_step(state, shift_fn, dt_2, **kwargs)
    state = stochastic_step(state, _dt, _kT, gamma)
    state = position_step(state, shift_fn, dt_2, **kwargs)
    state = state.set(force=force_fn(state.position, **kwargs))
    state = momentum_step(state, dt_2)

    return state

  return init_fn, step_fn


def _normalize_shear_schedule(
    shear_schedule: Union[Callable[[Array], Array], Dict[str, Callable[[Array], Array]], None]
) -> Tuple[Callable[[Array], Array], Callable[[Array], Array], Callable[[Array], Array]]:
  """Return per-plane shear callables for xy/xz/yz with zero fallbacks."""
  def _as_shear_float(value, ref=None):
    arr = jnp.asarray(value)
    if ref is None:
      dtype = jnp.result_type(arr, f32)
    else:
      dtype = jnp.result_type(arr, jnp.asarray(ref), f32)
    return arr.astype(dtype)

  def _wrap(fn):
    if fn is None:
      return lambda t: _as_shear_float(0.0, t)
    return lambda t: _as_shear_float(fn(t), t)

  if isinstance(shear_schedule, dict):
    return (
        _wrap(shear_schedule.get('xy')),
        _wrap(shear_schedule.get('xz')),
        _wrap(shear_schedule.get('yz')),
    )
  if callable(shear_schedule):
    return _wrap(shear_schedule), _wrap(None), _wrap(None)
  return _wrap(None), _wrap(None), _wrap(None)


def _normalize_rpy_shear_vector_schedule(
    shear_vector_schedule: Optional[Callable[[Array], Sequence[Array]]]
) -> Tuple[Callable[[Array], Array], Callable[[Array], Array], Callable[[Array], Array]]:
  """Return shear callables (xy, xz, yz) from a vector schedule."""

  def _as_shear_float(value, ref=None):
    arr = jnp.asarray(value)
    if ref is None:
      dtype = jnp.result_type(arr, f32)
    else:
      dtype = jnp.result_type(arr, jnp.asarray(ref), f32)
    return arr.astype(dtype)

  def _zero(t):
    return _as_shear_float(0.0, t)

  if shear_vector_schedule is None:
    return _zero, _zero, _zero
  if not callable(shear_vector_schedule):
    raise ValueError("shear_vector_schedule must be callable or None.")

  def _eval_vec(t):
    values = shear_vector_schedule(t)
    try:
      gamma_xy, gamma_xz, gamma_yz = values
    except (TypeError, ValueError) as err:
      raise ValueError(
          "shear_vector_schedule(t) must return (gamma_xy, gamma_xz, gamma_yz)."
      ) from err
    return (
        _as_shear_float(gamma_xy, t),
        _as_shear_float(gamma_xz, t),
        _as_shear_float(gamma_yz, t),
    )

  return (
      lambda t: _eval_vec(t)[0],
      lambda t: _eval_vec(t)[1],
      lambda t: _eval_vec(t)[2],
  )


def _make_shear_at(sf_xy, sf_xz, sf_yz):
  """Return a `(time, dim) -> (gamma_xy, gamma_xz, gamma_yz)` shear helper."""
  def _as_shear_float(value, ref=None):
    arr = jnp.asarray(value)
    if ref is None:
      dtype = jnp.result_type(arr, f32)
    else:
      dtype = jnp.result_type(arr, jnp.asarray(ref), f32)
    return arr.astype(dtype)

  def _shear_at(time, dim):
    gamma_xy = _as_shear_float(sf_xy(time), time)
    if dim >= 3:
      gamma_xz = _as_shear_float(sf_xz(time), time)
      gamma_yz = _as_shear_float(sf_yz(time), time)
    else:
      gamma_xz = gamma_yz = _as_shear_float(0.0, gamma_xy)
    return gamma_xy, gamma_xz, gamma_yz
  return _shear_at


def _reduce_shear_strain(gamma_xy, gamma_xz, gamma_yz, dim):
  """Reduce shear strain into [-0.5, 0.5) and return integer remap counters."""
  gamma_xy = jnp.asarray(gamma_xy)
  gamma_xy = gamma_xy.astype(jnp.result_type(gamma_xy, f32))
  half_xy = jnp.asarray(0.5, dtype=gamma_xy.dtype)
  m_xy = jnp.floor(gamma_xy + half_xy)
  if dim >= 3:
    gamma_xz = jnp.asarray(gamma_xz).astype(jnp.result_type(gamma_xz, gamma_xy))
    gamma_yz = jnp.asarray(gamma_yz).astype(jnp.result_type(gamma_yz, gamma_xy))
    half_xz = jnp.asarray(0.5, dtype=gamma_xz.dtype)
    half_yz = jnp.asarray(0.5, dtype=gamma_yz.dtype)
    m_xz = jnp.floor(gamma_xz + half_xz)
    m_yz = jnp.floor(gamma_yz + half_yz)
  else:
    gamma_xz = gamma_yz = jnp.zeros((), dtype=gamma_xy.dtype)
    m_xz = m_yz = jnp.zeros((), dtype=jnp.int32)
  return (
      gamma_xy - m_xy,
      gamma_xz - m_xz,
      gamma_yz - m_yz,
      m_xy.astype(jnp.int32),
      m_xz.astype(jnp.int32),
      m_yz.astype(jnp.int32),
  )


def _apply_fractional_shear_remap(R, m_xy, m_xz, m_yz, dim):
  """Apply the unimodular fractional-coordinate remap for shearing(..., remap=True)."""
  return space.shear_remap_fractional_positions(R, m_xy, m_xz, m_yz, dim=dim)


# Exact Lees-Edwards bookkeeping from a step-indexed schedule.
# -----------------------------------------------------------------------------
# All shear integrators take an optional `strain_schedule`
# (`space.integer_shear_schedule`). With it, the flip count, the remap and the
# reduced tilt of every step come from integer arithmetic on the step counter,
# through the helpers below, and never from a float time.


def _check_strain_schedule(strain_schedule, *, dt, remap: bool, name: str,
                           float_schedule=None):
  """Validate the `strain_schedule` argument of a shear integrator."""
  if strain_schedule is None:
    return
  if not isinstance(strain_schedule, space.IntegerShearSchedule):
    raise TypeError(
        f"{name}: strain_schedule must come from space.integer_shear_schedule; "
        f"got {type(strain_schedule).__name__}.")
  if float_schedule is not None:
    raise ValueError(
        f"{name}: pass either strain_schedule or a float shear schedule, not "
        f"both.")
  if not remap:
    raise ValueError(f"{name}: strain_schedule requires remap=True.")
  dt_float = float(dt)
  dt_exact = float(strain_schedule.dt)
  if abs(dt_float - dt_exact) > 1e-6 * abs(dt_exact):
    raise ValueError(
        f"{name}: dt = {dt_float!r} differs from the strain_schedule's dt = "
        f"{strain_schedule.dt}.")


def _schedule_reduced_shear(strain_schedule, step):
  """Reduced tilts `(xy, xz, yz)` (float32) and xy flip count at local `step`."""
  m_xy, r_xy = strain_schedule(step)
  zero = f32(0.0)
  return r_xy, zero, zero, m_xy


def _schedule_shear_step(integrator_position, strain_schedule, prev_step, *,
                         fractional_coordinates: bool):
  """Remap positions over `prev_step -> prev_step + 1`; reduced tilts after it.

  The single implementation used by every shear integrator (and by drivers
  through `strain_schedule.remap`), so integrator and driver agree bitwise.
  """
  prev_step = jnp.asarray(prev_step).astype(jnp.int32)
  if fractional_coordinates:
    integrator_position = strain_schedule.remap(integrator_position, prev_step)
  curr_xy, curr_xz, curr_yz, _ = _schedule_reduced_shear(
      strain_schedule, prev_step + jnp.int32(1))
  return integrator_position, curr_xy, curr_xz, curr_yz


def _schedule_velocity_gradient(box, strain_rate, dim):
  """Exact ambient velocity gradient `L = dH/dt . H^{-1}` of steady xy shear.

  With `H[0, 1] = base + gamma H[1, 1]` and only gamma_xy changing,
  `dH/dt = gdot H[1, 1] e_x e_y^T`, so `L[0, 1] = gdot` and, for a base box
  with a yz tilt, `L[0, 2] = -gdot H[1, 2] / H[2, 2]`; all other entries are
  zero. No finite difference of the strain is taken.
  """
  box = jnp.asarray(box)
  rate = jnp.asarray(strain_rate, dtype=box.dtype)
  L = jnp.zeros((dim, dim), dtype=box.dtype).at[0, 1].set(rate)
  if dim >= 3:
    L = L.at[0, 2].set(-rate * box[1, 2] / box[2, 2])
  return L


@dataclasses.dataclass
class BrownianState:
  """A tuple containing state information for Brownian dynamics.

  Attributes:
    position: The current position of the particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    mobility: The mobility of particles. Will either be a float or an ndarray
      of floats with shape `[n]`. It is not really time-dependent but we include it
      in the state so that it can be overridden at each step if desired.
      (for example, to implement spatially varying mobility, which is NOT
      supported at this time).
    rng: The current state of the random number generator.
  """
  position: Array
  mobility: Array
  rng: Array


def brownian(energy_or_force: Callable[..., Array],
             shift: ShiftFn,
             dt: float,
             kT: float,
             mobility) -> Simulator:
  """Simulation of Brownian dynamics with explicit (possibly per-particle) mobility.

  Implements the overdamped Langevin (Brownian) update using Euler–Maruyama:

    R_{t+dt} = R_t + μ ∘ F(R_t) dt + sqrt(2 μ kT dt) ∘ ξ,

  where μ ("mobility") can be a scalar or per-particle array; broadcasting over
  coordinates is supported when μ has shape [n, 1].

  Args:
    energy_or_force: Callable returning either an energy or a force given positions
      of shape `[n, spatial_dimension]`. Energies are converted to forces via
      `quantity.canonicalize_force`.
    shift: Position update function handling boundary conditions. Called as
      `shift(R, dR, **kwargs)` and should return the shifted positions.
    dt: Integrator time step (float).
    kT: Thermal energy (k_B T) in the same units as the potential energy.
    mobility: Mobility μ. Can be a scalar or ndarray with shape `[n]` or `[n,1]`.

  Returns:
    A pair `(init_fn, apply_fn)` consistent with other JAX MD simulators.
  """
  force_fn = quantity.canonicalize_force(energy_or_force)

  # Ensure `dt` is a static JAX scalar with the right dtype.
  (_dt,) = static_cast(dt)

  @jit
  def init_fn(key, R, **kwargs):
    # Stash μ in the state; allow overriding at init via kwargs if desired.
    mu = kwargs.get('mobility', mobility)
    state = BrownianState(R, mu, key)
    # Reshape μ for broadcasting with positions (e.g., [n] -> [n,1]).
    state = canonicalize_mobility(state)
    return state

  @jit
  def apply_fn(state, **kwargs):
    # Allow temperature to be overridden at step time.
    _kT = kwargs.get('kT', kT)

    R, mu, key = dataclasses.astuple(state)

    # Compute deterministic force.
    F = force_fn(R, **kwargs)

    # Draw i.i.d. standard normal noise per coordinate.
    key, split = random.split(key)
    xi = random.normal(split, R.shape, R.dtype)

    # Broadcast μ to coordinates: expected shapes are scalar or [n,1].
    mu = jnp.asarray(mu, dtype=R.dtype)

    # Brownian increment: μ F dt + sqrt(2 μ kT dt) ξ
    dR = mu * F * _dt + jnp.sqrt(f32(2) * mu * _kT * _dt) * xi
    R  = shift(R, dR, **kwargs)

    return BrownianState(R, mu, key)

  return init_fn, apply_fn


@dataclasses.dataclass
class ShearedBrownianState:
  """A tuple containing state information for Brownian dynamics.

  Attributes:
    position: The current position of the particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    mobility: The mobility of particles. Will either be a float or an ndarray
    time: The current simulation time (float).
    rng: The current state of the random number generator.
    force: Deterministic force on each particle; shape `[n, spatial_dimension]`.
    step: Integer step counter (int32), the local step of a `strain_schedule`.
  """
  position: Array
  mobility: Array
  rng: Array
  time: float
  force: Array
  step: Array = 0


def brownian_with_shear(energy_or_force: Callable[..., Array],
                        shift: ShiftFn,
                        dt: float,
                        kT: float,
                        mobility,
                        shear_schedule: Union[Callable[[Array], Array], Dict[str, Callable[[Array], Array]], None] = None,
                        t0: float = 0.0,
                        fractional_coordinates: bool = True,
                        remap = True,
                        strain_schedule: Optional[space.IntegerShearSchedule] = None
                        ) -> Simulator:
  """Overdamped Langevin (Brownian) dynamics under simple shear with PBCs.

  This integrator advances positions using Euler-Maruyama in the presence of a
  time-dependent simple shear defined by a user-specified schedule.
  The update is:

    R_{t+dt} = shift(R_t, μ ∘ F(R_t) dt + sqrt(2 μ kT dt) ∘ ξ; gamma)

  where `mu` (mobility) can be a scalar or per-particle array, `F` is the force
  derived from `energy_or_force`, `ξ ~ N(0, I)`, and `gamma` is the reduced
  shear strain computed from `shear_rate * t` and (optionally) wrapped into
  `[-0.5, 0.5)` when `remap=True`.

  This routine also maintains useful diagnostics in the returned state:
  - `time`: the simulation clock.
  - `force`: the deterministic force used at the step.

  Expected geometry setup: construct `displacement`, `shift`, and `box_of`
  using `jax_md.space.shearing(...)` so that all components share a consistent
  definition of the sheared periodic boundary conditions. The `apply_fn`
  forwards `gamma` (the reduced shear) via `**kwargs` to both `shift` and the
  force function, enabling correct use with neighbor lists and sheared metrics.

  Args:
    energy_or_force: Callable mapping positions to an energy or to a force.
      Energies are converted to forces via `quantity.canonicalize_force`. The
      callable should accept `**kwargs` such as `gamma` and `neighbor` if
      required by your setup (e.g., neighbor-list aware pair functions).
    shift: Position update function handling boundary conditions, typically the
      `shift` returned by `space.shearing(...)`. It will be called as
      `shift(R, dR, gamma=..., ...)` each step.
    dt: Time step.
    kT: Thermal energy (k_B T) in the same units as the potential energy.
    mobility: Particle mobility μ. Can be a scalar or an array with shape
      `[n]` or `[n, 1]` (the latter broadcasts cleanly over coordinates). The
      value is stored in the state and can be overridden at initialization via
      `init_fn(..., mobility=...)`.
    shear_schedule: Either a single function returning the reduced shear `gamma(t)`
      (applied to the 'xy' tilt), or a dict mapping plane names ('xy','xz','yz')
      to functions of time. The geometry is determined by the provided
      `space.shearing` configuration.
    t0: Initial time.
    fractional_coordinates: If True, `R` are interpreted as fractional coordinates
      inside the unit cell; real positions are obtained via
      `space.transform(box_of(...), R)`. For stress, real positions are used.
    remap: If True, apply a nearest-integer remap so that `gamma` is kept in
      `[-0.5, 0.5)` and, when using fractional positions, apply the exact
      unimodular change-of-basis to keep coordinates inside the base cell.
    strain_schedule: Optional exact schedule from
      `space.integer_shear_schedule(rate, dt, step0=k0)`, used instead of
      `shear_schedule` (which must then be None). The flip count, remap and
      reduced strain of each step then come from integer arithmetic on the
      global step `k0 + state.step`; `state.time` is only for logging.

  Returns:
    A pair `(init_fn, apply_fn)`:
      - `init_fn(key, R, **kwargs)` -> ShearedBrownianState. Recognizes an
        optional `mobility` override.
      - `apply_fn(state, **kwargs)` -> ShearedBrownianState. Recognizes an
        optional `kT` override and forwards all other `**kwargs` (including
        `neighbor`, etc.) to the force and shift functions. The field
        `state.time` is advanced by `dt` each call.

  Example:
    disp, shift, box_of = space.shearing(box=H0, shear_schedule=sr_fn,
                                         remap=True, fractional_coordinates=True)
    pair_fn = smap.pair_neighbor_list(..., displacement_or_metric=disp, ...)
    init_fn, apply_fn = simulate.brownian_with_shear(pair_fn, shift, dt, kT,
                                                     mobility=1.0,
                                                     shear_schedule=sr_fn,
                                                     fractional_coordinates=True,
                                                     remap=True)
    state = init_fn(key, R0)
    state = apply_fn(state, neighbor=nbrs)  # kwargs forwarded as needed
    stress_fn = rheo.make_pairwise_stress_fn(pair_energy_for_stress)
    stress = stress_fn(state.position, box_of(t=state.time),
                       neighbor=nbrs, fractional_coordinates=True)

  Notes:
    - The mobility stored in the state is canonicalized for broadcasting.
    - Stress is no longer accumulated inside the integrator; derive a stress
      function with `rheo.make_pairwise_stress_fn(pair_energy_for_stress)` and
      evaluate it outside the integration loop using the current positions and
      box (e.g., `box_of(t=state.time)` when using sheared boxes).
  """
  
  force_fn = quantity.canonicalize_force(energy_or_force)

  # Ensure `dt` is a static JAX scalar with the right dtype.
  _dt = f32(dt)
  t0 = f32(t0)

  _check_strain_schedule(strain_schedule, dt=dt, remap=remap,
                         name='brownian_with_shear',
                         float_schedule=shear_schedule)
  sf_xy, sf_xz, sf_yz = _normalize_shear_schedule(shear_schedule)
  shear_at = _make_shear_at(sf_xy, sf_xz, sf_yz)

  @jit
  def init_fn(key, R, **kwargs):
    # Stash μ in the state; allow overriding at init via kwargs if desired.
    mu = kwargs.get('mobility', mobility)
    # Initial gamma and current box for stress/real positions.
    # Use reduced gamma to match neighbor-list/space kernels.
    dim = R.shape[1]
    time0 = jnp.array(t0, dtype=R.dtype)
    gamma_xy, gamma_xz, gamma_yz = shear_at(time0, dim)
      
    if strain_schedule is not None:
      curr_xy, curr_xz, curr_yz, _ = _schedule_reduced_shear(
          strain_schedule, jnp.int32(0))
    elif remap:
      curr_xy, curr_xz, curr_yz, _, _, _ = _reduce_shear_strain(
          gamma_xy, gamma_xz, gamma_yz, dim)
    else:
      curr_xy, curr_xz, curr_yz = gamma_xy, gamma_xz, gamma_yz

    # Compute deterministic force at t0 (passes gamma for sheared BCs if needed).
    init_kwargs = dict(kwargs)
    if dim >= 3:
      init_kwargs.update({'gamma_xy': curr_xy, 'gamma_xz': curr_xz, 'gamma_yz': curr_yz})
    else:
      init_kwargs['gamma'] = curr_xy
    F0 = force_fn(R, **init_kwargs)

    state = ShearedBrownianState(position=R, mobility=mu, rng=key,  #type: ignore
                                 time=t0, force=F0, #type: ignore
                                 step=jnp.array(0, dtype=jnp.int32))
    
    # Reshape μ for broadcasting with positions (e.g., [n] -> [n,1]).
    state = canonicalize_mobility(state)
    return state
  
  @jit
  def apply_fn(state, **kwargs):
    # Allow temperature to be overridden at step time.
    _kT = kwargs.get('kT', kT)

    R, mu, key, time = state.position, state.mobility, state.rng, state.time
    prev_step = jnp.asarray(state.step, dtype=jnp.int32)
    dim = R.shape[1]

    if strain_schedule is not None:
      R, curr_xy, curr_xz, curr_yz = _schedule_shear_step(
          R, strain_schedule, prev_step,
          fractional_coordinates=fractional_coordinates)
    elif remap:
      # --- Shear handling: compute reduced gamma and optional integer remap ---
      # Unwrapped shears at start/end of the step
      prev_xy, prev_xz, prev_yz = shear_at(time, dim)
      curr_xy, curr_xz, curr_yz = shear_at(time + _dt, dim)

      # Nearest-integer counters (how many unit tilts elapsed)
      _, _, _, m_prev_xy, m_prev_xz, m_prev_yz = _reduce_shear_strain(
          prev_xy, prev_xz, prev_yz, dim)
      curr_xy, curr_xz, curr_yz, m_curr_xy, m_curr_xz, m_curr_yz = _reduce_shear_strain(
          curr_xy, curr_xz, curr_yz, dim)
      m_xy = (m_curr_xy - m_prev_xy).astype(jnp.int32)
      m_xz = (m_curr_xz - m_prev_xz).astype(jnp.int32)
      m_yz = (m_curr_yz - m_prev_yz).astype(jnp.int32)

      # If we store fractional coordinates and a tilt index changed, apply the exact
      # unimodular change-of-basis map to the coordinates. Handle 2D and 3D.
      if fractional_coordinates:
        R = _apply_fractional_shear_remap(R, m_xy, m_xz, m_yz, dim)
    else:
      curr_xy, curr_xz, curr_yz = shear_at(time + _dt, dim)

    # Expose the reduced shear to downstream kernels (displacement/shift)
    if dim >= 3:
      kwargs.update({'gamma_xy': curr_xy, 'gamma_xz': curr_xz, 'gamma_yz': curr_yz})
    else:
      kwargs['gamma'] = curr_xy
    
    # Compute deterministic force.
    F = force_fn(R, **kwargs)

    # Now, advance time.
    # Draw i.i.d. standard normal noise per coordinate.
    key, split = random.split(key)
    xi = random.normal(split, R.shape, R.dtype)

    # Broadcast μ to coordinates: expected shapes are scalar or [n,1].
    mu = jnp.asarray(mu, dtype=R.dtype)

    # Brownian increment: μ F dt + sqrt(2 μ kT dt) ξ
    dR = mu * F * _dt + jnp.sqrt(f32(2) * mu * _kT * _dt) * xi
    R  = shift(R, dR, **kwargs)
    # Package updated state, canonicalize mobility broadcasting, and return.
    new_state = ShearedBrownianState(position=R, mobility=mu, rng=key, #type: ignore
                                     time=time + _dt, force=F, #type: ignore
                                     step=prev_step + jnp.int32(1))
    new_state = canonicalize_mobility(new_state)
    return new_state
  
  return init_fn, apply_fn


@dataclasses.dataclass
class RPYState:
  """State for RPY Brownian dynamics with split-Ewald mobility.

  `integrator_position` follows the RPY coordinate convention:
  fractional when `fractional_coordinates=True`, real when False.
  `real_position` stores the real-space trajectory representation.
  """
  real_position: Array
  integrator_position: Array
  rpy_state: hydro_rpy.RpyState
  rng: Array


@dataclasses.dataclass
class ShearedRPYState:
  """State for RPY dynamics under shear.

  `integrator_position` follows the RPY coordinate convention:
  fractional when `fractional_coordinates=True`, real when False.
  `real_position` stores the real-space trajectory representation.
  """
  real_position: Array
  integrator_position: Array
  rpy_state: hydro_rpy.RpyState
  rng: Array
  step: Array
  time: float
  force: Array


def _build_rpy_operator_with_brownian(
    *,
    space_fns: Tuple[Callable, ...],
    a: Union[float, Sequence[float]],
    delta_cut: Optional[float],
    xi: float,
    eta: float,
    rcut: Optional[float],
    P: Optional[int],
    Mgrid: Optional[int],
    Mx: Optional[int],
    My: Optional[int],
    Mz: Optional[int],
    theta: Optional[float],
    fractional_coordinates: bool,
    dr_threshold: Optional[float],
    capacity_multiplier: float,
    disable_cell_list: bool,
    neighbor_format,
    extra_capacity: int,
    lattice_extent: Optional[int],
    lattice_extra: float,
    box_jump_threshold: Optional[float],
    real_space_mode: str,
    real_space_first: bool,
) -> Tuple[Callable, Callable]:
  rpy_init, rpy_apply = hydro_rpy.build_rpy_mobility(
      space_fns,
      a,
      xi,
      eta,
      rcut=rcut,
      P=P,
      Mgrid=Mgrid,
      Mx=Mx,
      My=My,
      Mz=Mz,
      theta=theta,
      fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      neighbor_format=neighbor_format,
      extra_capacity=extra_capacity,
      lattice_extent=lattice_extent,
      lattice_extra=lattice_extra,
      box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode,
      real_space_first=real_space_first,
      delta_cut=delta_cut,
  )
  apply_with_brownian = getattr(rpy_apply, 'with_brownian', None)
  if apply_with_brownian is None:
    raise ValueError(
        "build_rpy_mobility did not provide with_brownian; "
        "RPY wrappers require Brownian sampling support."
    )
  return rpy_init, apply_with_brownian


def _rpy_force_and_increment(
    *,
    force_fn: Callable[..., Array],
    apply_with_brownian: Callable,
    rpy_state: hydro_rpy.RpyState,
    integrator_position: Array,
    key: Array,
    step_kwargs: Dict[str, Any],
    kT: float,
    dt: float,
    mr_iters: int,
) -> Tuple[Array, Array, Array, hydro_rpy.RpyState, Array]:
  force = force_fn(integrator_position, **step_kwargs)
  key, brownian_key = random.split(key)
  velocities, dB, rpy_state, _, _, _ = apply_with_brownian(
      rpy_state,
      integrator_position,
      force,
      brownian_key,
      kT=kT,
      dt=dt,
      mr_iters=mr_iters,
      **step_kwargs,
  )
  return force, velocities, dB, rpy_state, key


def _rpy_update_positions(
    *,
    shift_fn: Callable[..., Array],
    integrator_position: Array,
    real_position: Array,
    displacement_real: Array,
    step_kwargs: Dict[str, Any],
) -> Tuple[Array, Array]:
  integrator_position = shift_fn(integrator_position, displacement_real, **step_kwargs)
  real_position = real_position + displacement_real
  return integrator_position, real_position


def _shear_kwargs_from_dim(dim: int, gamma_xy, gamma_xz, gamma_yz) -> Dict[str, Array]:
  if dim >= 3:
    return {'gamma_xy': gamma_xy, 'gamma_xz': gamma_xz, 'gamma_yz': gamma_yz}
  return {'gamma': gamma_xy}


def _current_box_from_reduced_shear(
    box_of: Callable[..., Box],
    dim: int,
    gamma_xy,
    gamma_xz,
    gamma_yz,
) -> Box:
  if dim >= 3:
    return box_of(gamma_xy=gamma_xy, gamma_xz=gamma_xz, gamma_yz=gamma_yz)
  return box_of(gamma=gamma_xy)


def _init_reduced_shear(sf_xy, sf_xz, sf_yz, t0, dim: int, remap: bool,
                        strain_schedule=None):
  if strain_schedule is not None:
    curr_xy, curr_xz, curr_yz, _ = _schedule_reduced_shear(
        strain_schedule, jnp.int32(0))
    return curr_xy, curr_xz, curr_yz
  curr_xy = f32(sf_xy(t0))
  if dim >= 3:
    curr_xz = f32(sf_xz(t0))
    curr_yz = f32(sf_yz(t0))
  else:
    curr_xz = curr_yz = f32(0.0)
  if remap:
    curr_xy, curr_xz, curr_yz, _, _, _ = _reduce_shear_strain(
        curr_xy, curr_xz, curr_yz, dim)
  return curr_xy, curr_xz, curr_yz


def _step_reduced_shear_and_remap(
    integrator_position: Array,
    *,
    sf_xy,
    sf_xz,
    sf_yz,
    time_prev,
    time_next,
    dim: int,
    remap: bool,
    fractional_coordinates: bool,
    strain_schedule=None,
    prev_step=None,
) -> Tuple[Array, Array, Array, Array]:
  if strain_schedule is not None:
    return _schedule_shear_step(
        integrator_position, strain_schedule, prev_step,
        fractional_coordinates=fractional_coordinates)
  if remap:
    prev_xy = f32(sf_xy(time_prev))
    curr_xy = f32(sf_xy(time_next))
    if dim >= 3:
      prev_xz = f32(sf_xz(time_prev))
      curr_xz = f32(sf_xz(time_next))
      prev_yz = f32(sf_yz(time_prev))
      curr_yz = f32(sf_yz(time_next))
    else:
      prev_xz = curr_xz = prev_yz = curr_yz = f32(0.0)

    _, _, _, m_prev_xy, m_prev_xz, m_prev_yz = _reduce_shear_strain(
        prev_xy, prev_xz, prev_yz, dim)
    curr_xy, curr_xz, curr_yz, m_curr_xy, m_curr_xz, m_curr_yz = _reduce_shear_strain(
        curr_xy, curr_xz, curr_yz, dim)
    m_xy = (m_curr_xy - m_prev_xy).astype(jnp.int32)
    m_xz = (m_curr_xz - m_prev_xz).astype(jnp.int32)
    m_yz = (m_curr_yz - m_prev_yz).astype(jnp.int32)

    if fractional_coordinates:
      integrator_position = _apply_fractional_shear_remap(
          integrator_position, m_xy, m_xz, m_yz, dim)
  else:
    curr_xy = f32(sf_xy(time_next))
    if dim >= 3:
      curr_xz = f32(sf_xz(time_next))
      curr_yz = f32(sf_yz(time_next))
    else:
      curr_xz = curr_yz = f32(0.0)
  return integrator_position, curr_xy, curr_xz, curr_yz


def rpy(space_fns: Tuple[Callable, ...],
        energy_or_force: Callable[..., Array],
        dt: float,
        kT: float,
        *,
        a: Union[float, Sequence[float]],
        delta_cut: Optional[float] = None,
        xi: float,
        eta: float,
        rcut: Optional[float] = None,
        P: Optional[int] = None,
        Mgrid: Optional[int] = None,
        Mx: Optional[int] = None,
        My: Optional[int] = None,
        Mz: Optional[int] = None,
        theta: Optional[float] = None,
        fractional_coordinates: bool = True,
        dr_threshold: Optional[float] = None,
        capacity_multiplier: float = 1.25,
        disable_cell_list: bool = False,
        neighbor_format=partition.NeighborListFormat.OrderedSparse,
        extra_capacity: int = 0,
        lattice_extent: Optional[int] = None,
        lattice_extra: float = 0.0,
        box_jump_threshold: Optional[float] = None,
        real_space_mode: str = 'auto',
        mr_iters: int = 10,
        real_space_first: bool = True) -> Simulator:
  """Brownian dynamics with hydrodynamic interactions via Spectral Ewald.

  Discretely polydisperse UF dynamics passes a table of radii as ``a``; the
  returned initializer then takes per-particle ``radii=`` (matched against
  that table) or integer ``species=`` labels.
  """
  if len(space_fns) < 2:
    raise ValueError("space_fns must contain displacement and shift functions.")

  _, shift_fn = space_fns[:2]
  force_fn = quantity.canonicalize_force(energy_or_force)
  (_dt,) = static_cast(dt)

  rpy_init, apply_with_brownian = _build_rpy_operator_with_brownian(
      space_fns=space_fns,
      a=a,
      delta_cut=delta_cut,
      xi=xi,
      eta=eta,
      rcut=rcut,
      P=P,
      Mgrid=Mgrid,
      Mx=Mx,
      My=My,
      Mz=Mz,
      theta=theta,
      fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      neighbor_format=neighbor_format,
      extra_capacity=extra_capacity,
      lattice_extent=lattice_extent,
      lattice_extra=lattice_extra,
      box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode,
      real_space_first=real_space_first,
  )

  def init_fn(key, R, *, radii=None, species=None, **kwargs):
    integrator_position = jnp.asarray(R)
    rpy_state = rpy_init(
        integrator_position, radii=radii, species=species, **kwargs)
    box_matrix = rpy_state.real.box_matrix
    real_position = space.transform(box_matrix, integrator_position)
    return RPYState(real_position=real_position,
                    integrator_position=integrator_position,
                    rpy_state=rpy_state,
                    rng=key)

  def apply_fn(state, **kwargs):
    step_kwargs = dict(kwargs)
    _kT = step_kwargs.pop('kT', kT)
    _mr_iters = step_kwargs.pop('mr_iters', mr_iters)

    R_integrator = state.integrator_position
    R_real = state.real_position
    rpy_state = state.rpy_state
    key = state.rng

    _, velocities, dB, rpy_state, key = _rpy_force_and_increment(
        force_fn=force_fn,
        apply_with_brownian=apply_with_brownian,
        rpy_state=rpy_state,
        integrator_position=R_integrator,
        key=key,
        step_kwargs=step_kwargs,
        kT=_kT,
        dt=_dt,
        mr_iters=_mr_iters,
    )
    # Combine deterministic and stochastic increments consistently in REAL coordinates.
    # periodic_general with fractional_coordinates=True expects REAL displacement.
    # NOTE: RPY mobility already returns velocities and dB in real coordinates,
    # so no transformation is needed.
    displacement_real = _dt * velocities + dB
    R_integrator, R_real = _rpy_update_positions(
        shift_fn=shift_fn,
        integrator_position=R_integrator,
        real_position=R_real,
        displacement_real=displacement_real,
        step_kwargs=step_kwargs,
    )

    return RPYState(real_position=R_real,
                    integrator_position=R_integrator,
                    rpy_state=rpy_state,
                    rng=key)

  return init_fn, apply_fn


def rpy_with_shear(space_fns: Tuple[Callable, ...],
                   energy_or_force: Callable[..., Array],
                   dt: float,
                   kT: float,
                   *,
                   a: Union[float, Sequence[float]],
                   delta_cut: Optional[float] = None,
                   xi: float,
                   eta: float,
                   shear_vector_schedule: Optional[Callable[[Array], Sequence[Array]]] = None,
                   t0: float = 0.0,
                   fractional_coordinates: bool = True,
                   remap: bool = True,
                   rcut: Optional[float] = None,
                   P: Optional[int] = None,
                   Mgrid: Optional[int] = None,
                   Mx: Optional[int] = None,
                   My: Optional[int] = None,
                   Mz: Optional[int] = None,
                   theta: Optional[float] = None,
                   dr_threshold: Optional[float] = None,
                   capacity_multiplier: float = 1.25,
                   disable_cell_list: bool = False,
                   neighbor_format=partition.NeighborListFormat.OrderedSparse,
                   extra_capacity: int = 0,
                   lattice_extent: Optional[int] = None,
                   lattice_extra: float = 0.0,
                   box_jump_threshold: Optional[float] = None,
                   real_space_mode: str = 'auto',
                   mr_iters: int = 10,
                   real_space_first: bool = True,
                   strain_schedule: Optional[space.IntegerShearSchedule] = None
                   ) -> Simulator:
  """Spectral-Ewald RPY dynamics with the shearing box utilities.

  Stress diagnostics are not accumulated inside the integrator; derive a stress
  callable with `rheo.make_pairwise_stress_fn` and evaluate it externally if
  required. Runtime time is step-based with
  `state.time = t0 + state.step * dt`.

  Discretely polydisperse UF dynamics follows :func:`rpy`: pass a table of
  radii as ``a`` and per-particle ``radii=`` or ``species=`` to the returned
  initializer.

  Exact strain: pass `strain_schedule=space.integer_shear_schedule(rate, dt,
  step0=k0)` instead of `shear_vector_schedule` (which must then be None).
  The flip count, remap and reduced tilt of step `state.step` then come from
  integer arithmetic on the global step `k0 + state.step`, independent of
  float32 rounding of the time; `state.time` is only for logging. Without it
  the float schedule is used as before.
  """
  if len(space_fns) < 3:
    raise ValueError(
        "rpy_with_shear expects (displacement, shift, box_of) from space.shearing."
    )

  _, shift_fn, box_of = space_fns[:3]
  force_fn = quantity.canonicalize_force(energy_or_force)

  _dt = f32(dt)
  t0 = f32(t0)

  box = box_of(t=t0)
  dim = box.shape[0]

  _check_strain_schedule(strain_schedule, dt=dt, remap=remap,
                         name='rpy_with_shear',
                         float_schedule=shear_vector_schedule)
  sf_xy, sf_xz, sf_yz = _normalize_rpy_shear_vector_schedule(shear_vector_schedule)

  rpy_init, apply_with_brownian = _build_rpy_operator_with_brownian(
      space_fns=space_fns,
      a=a,
      delta_cut=delta_cut,
      xi=xi,
      eta=eta,
      rcut=rcut,
      P=P,
      Mgrid=Mgrid,
      Mx=Mx,
      My=My,
      Mz=Mz,
      theta=theta,
      fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      neighbor_format=neighbor_format,
      extra_capacity=extra_capacity,
      lattice_extent=lattice_extent,
      lattice_extra=lattice_extra,
      box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode,
      real_space_first=real_space_first,
  )

  def init_fn(key, R, **kwargs):
    integrator_position = jnp.asarray(R)
    shear_kwargs = dict(kwargs)
    radii = shear_kwargs.pop('radii', None)
    species = shear_kwargs.pop('species', None)

    curr_xy, curr_xz, curr_yz = _init_reduced_shear(
        sf_xy, sf_xz, sf_yz, t0, dim, remap, strain_schedule)
    shear_kwargs.update(_shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz))

    rpy_state = rpy_init(
        integrator_position, radii=radii, species=species, **shear_kwargs)
    F0 = force_fn(integrator_position, **shear_kwargs)

    if fractional_coordinates:
      box_matrix0 = rpy_state.real.box_matrix
      real_position0 = space.transform(box_matrix0, integrator_position)
    else:
      real_position0 = integrator_position

    step0 = jnp.array(0, dtype=jnp.int32)
    time0 = t0 + _dt * step0.astype(_dt.dtype)

    return ShearedRPYState(real_position=real_position0,
                           integrator_position=integrator_position,
                           rpy_state=rpy_state,
                           rng=key,
                           step=step0,
                           time=time0,
                           force=F0)

  def apply_fn(state, **kwargs):
    step_kwargs = dict(kwargs)
    _kT = step_kwargs.pop('kT', kT)
    _mr_iters = step_kwargs.pop('mr_iters', mr_iters)

    integrator_position = state.integrator_position
    real_position = state.real_position
    rpy_state = state.rpy_state
    key = state.rng
    prev_step = jnp.asarray(state.step, dtype=jnp.int32)
    next_step = prev_step + jnp.int32(1)
    time_prev = t0 + _dt * prev_step.astype(_dt.dtype)
    time_next = t0 + _dt * next_step.astype(_dt.dtype)

    integrator_position, curr_xy, curr_xz, curr_yz = _step_reduced_shear_and_remap(
        integrator_position,
        sf_xy=sf_xy,
        sf_xz=sf_xz,
        sf_yz=sf_yz,
        time_prev=time_prev,
        time_next=time_next,
        dim=dim,
        remap=remap,
        fractional_coordinates=fractional_coordinates,
        strain_schedule=strain_schedule,
        prev_step=prev_step,
    )

    step_kwargs.update(_shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz))
    current_box = _current_box_from_reduced_shear(
        box_of, dim, curr_xy, curr_xz, curr_yz)

    force, velocities, dB, rpy_state, key = _rpy_force_and_increment(
        force_fn=force_fn,
        apply_with_brownian=apply_with_brownian,
        rpy_state=rpy_state,
        integrator_position=integrator_position,
        key=key,
        step_kwargs=step_kwargs,
        kT=_kT,
        dt=_dt,
        mr_iters=_mr_iters,
    )
    displacement = _dt * velocities + dB
    integrator_position = shift_fn(integrator_position, displacement, **step_kwargs)
    if fractional_coordinates:
      real_position = space.transform(current_box, integrator_position)
    else:
      real_position = integrator_position

    return ShearedRPYState(real_position=real_position,
                           integrator_position=integrator_position,
                           rpy_state=rpy_state,
                           rng=key,
                           step=next_step,
                           time=time_next,
                           force=force)

  return init_fn, apply_fn


# -----------------------------------------------------------------------------
# Stresslet-constrained RPY Brownian dynamics (Fiore & Swan 2018)
# -----------------------------------------------------------------------------
@dataclasses.dataclass
class ConstrainedRPYState:
  """State for free stresslet-constrained RPY Brownian dynamics.

  `brownian_state` is the constrained midpoint stepper's own state
  (`hydro.rpy_brownian_constrained.ConstrainedBrownianState`): fractional
  positions, mobility state, the warm-start stresslet `(N, 5)`, the PRNG key,
  and an integer step counter. `real_position` stores the Cartesian trajectory
  representation; `time = t0 + step * dt`.
  """
  real_position: Array
  brownian_state: Any
  time: float


@dataclasses.dataclass
class ShearedConstrainedRPYState:
  """State for stresslet-constrained RPY Brownian dynamics under shear.

  Mirrors `ConstrainedRPYState`; the Lees-Edwards remap of the fractional
  positions is applied to `brownian_state.positions` each step before the
  constrained stepper advances them.
  """
  real_position: Array
  brownian_state: Any
  time: float


def _resolve_box_matrix_for_params(space_fns: Tuple[Callable, ...],
                                   t0: float) -> Tuple[Array, int]:
  """Best-effort physical box matrix (and spatial dim) for `estimate_rpy_params`.

  For a sheared space (`(displacement, shift, box_of)`) the box is read from
  `box_of(t=t0)`. For a free `space.periodic_general` space the box matrix is
  recovered from the `box` free variable captured in the displacement closure.
  Raises if it cannot be inferred, so the caller can ask for explicit params.
  """
  displacement_fn = space_fns[0]
  box_fn = space_fns[2] if len(space_fns) > 2 else None
  if box_fn is not None:
    box = jnp.asarray(box_fn(t=float(t0)))
    return box, int(box.shape[0])

  closure = getattr(displacement_fn, '__closure__', None) or ()
  freevars = getattr(getattr(displacement_fn, '__code__', None),
                     'co_freevars', ()) or ()
  for name, cell in zip(freevars, closure):
    if name not in ('box', '_box'):
      continue
    arr = jnp.asarray(cell.cell_contents)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
      return arr, int(arr.shape[0])
    if arr.ndim == 1:
      return jnp.diag(arr), int(arr.shape[0])
    break
  raise ValueError(
      "Could not infer a box matrix for automatic Ewald-parameter estimation. "
      "Pass xi (and, if desired, rcut/P/Mgrid/theta/lattice_extent) explicitly, "
      "or use a space built from a (spatial_dim, spatial_dim) box matrix.")


def _resolve_constrained_ewald_params(
    *,
    space_fns: Tuple[Callable, ...],
    a: float,
    t0: float,
    xi: Optional[float],
    rcut: Optional[float],
    P: Optional[int],
    Mgrid: Optional[int],
    theta: Optional[float],
    lattice_extent: Optional[int],
    tol: Optional[float],
    n_particles: Optional[int],
    phi: Optional[float],
    shear_vector_schedule: Optional[Callable[[Array], Sequence[Array]]] = None,
    shear_t_bounds: Optional[Tuple[float, float]] = None,
    shear_remap: bool = False,
) -> Tuple[float, Optional[float], Optional[int], Optional[int],
           Optional[float], Optional[int]]:
  """Fill any unset Ewald parameters from `estimate_rpy_params`.

  When `tol` is set and at least one of `{xi, rcut, P, Mgrid,
  lattice_extent}` is `None`, the Fiore (2017) estimator is run and fills the
  unset parameters; explicitly supplied values are always preserved (an
  explicit `xi` is forwarded as `xi_override`). With `tol=None` the caller is
  fully explicit: parameters pass through unchanged, but then `xi` is required.

  `theta` is deliberately *not* part of that set. A `None` theta is not an
  unset parameter: it is the documented request for `choose_theta` to derive
  the window width from the grid actually in use. Treating it as unset both
  fired the estimator on otherwise fully-explicit calls and injected a theta
  computed for the estimator's own `(P, M)` into a caller-forced grid, which
  is the wrong window width for that grid. The estimate's theta is therefore
  adopted only when the estimate also supplied both `P` and `Mgrid`.
  """
  unset = any(p is None for p in (xi, rcut, P, Mgrid, lattice_extent))
  if not unset:
    return xi, rcut, P, Mgrid, theta, lattice_extent
  if tol is None:
    if xi is None:
      raise ValueError(
          "Automatic Ewald-parameter estimation needs a tolerance: pass xi=... "
          "explicitly, or tol=... so xi/rcut/P/Mgrid/theta can be estimated.")
    return xi, rcut, P, Mgrid, theta, lattice_extent

  box, dim = _resolve_box_matrix_for_params(space_fns, t0)
  N = int(n_particles) if n_particles is not None else 1
  if phi is not None:
    phi_val = float(phi)
  elif n_particles is not None:
    volume = float(jnp.abs(jnp.linalg.det(box)))
    phi_val = N * (4.0 / 3.0) * float(np.pi) * float(a) ** 3 / volume
  else:
    # Underspecified: xi falls back to the xi*a ~= 0.5 heuristic (Fiore Table I).
    phi_val = 0.0

  est = hydro_rpy.estimate_rpy_params(
      tol=float(tol),
      A=box,
      a=float(a),
      N=N,
      phi=phi_val,
      xi_override=None if xi is None else float(xi),
      shear_vector_schedule=shear_vector_schedule,
      shear_t_bounds=shear_t_bounds,
      shear_remap=shear_remap,
  )
  return (
      xi if xi is not None else float(est.xi),
      rcut if rcut is not None else float(est.rcut),
      P if P is not None else int(est.P),
      Mgrid if Mgrid is not None else int(est.M),
      _resolve_estimated_theta(theta, P, Mgrid, est),
      lattice_extent if lattice_extent is not None else int(est.lattice_extent),
  )


def _resolve_estimated_theta(theta, P, Mgrid, est):
  """Adopt the estimate's theta only when the estimate owns the grid.

  `est.theta` is `choose_theta(est.P, est.xi, est.M)`. If the caller pinned
  `P` or `Mgrid`, that window width belongs to a different grid, so returning
  `None` is correct: the mobility then derives theta from the grid it is
  actually building.
  """
  if theta is not None:
    return float(theta)
  if P is not None or Mgrid is not None:
    return None
  return float(est.theta)


def _build_constrained_brownian_stepper(
    *,
    space_fns: Tuple[Callable, ...],
    a: float,
    xi: float,
    eta: float,
    kT: float,
    dt: float,
    force_fn: Optional[Callable[..., Array]],
    integrator: str,
    torque_fn: Optional[Callable[..., Array]],
    with_torque: bool,
    mr_iters: int,
    lanczos_tol: float,
    solve_tol: float,
    solve_maxiter: int,
    return_residual: bool,
    rcut: Optional[float],
    P: Optional[int],
    Mgrid: Optional[int],
    Mx: Optional[int],
    My: Optional[int],
    Mz: Optional[int],
    theta: Optional[float],
    fractional_coordinates: bool,
    dr_threshold: Optional[float],
    capacity_multiplier: float,
    disable_cell_list: bool,
    neighbor_format,
    extra_capacity: int,
    lattice_extent: Optional[int],
    lattice_extra: float,
    box_jump_threshold: Optional[float],
    real_space_mode: str,
    real_space_first: bool,
) -> Tuple[Callable, Callable]:
  """Build the constrained Brownian `(brownian_init_fn, step_fn)` pair.

  Wraps `build_rpy_mobility(..., use_stresslet=True, constrained=True)` and its
  `apply_fn.make_brownian_step` so the integrators below share one construction
  path (mirrors `_build_rpy_operator_with_brownian` for the unconstrained case).
  """
  _, apply_fn = hydro_rpy.build_rpy_mobility(
      space_fns,
      a,
      xi,
      eta,
      rcut=rcut,
      P=P,
      Mgrid=Mgrid,
      Mx=Mx,
      My=My,
      Mz=Mz,
      theta=theta,
      include_brownian=True,
      fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold,
      capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list,
      neighbor_format=neighbor_format,
      extra_capacity=extra_capacity,
      lattice_extent=lattice_extent,
      lattice_extra=lattice_extra,
      box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode,
      real_space_first=real_space_first,
      use_stresslet=True,
      constrained=True,
      solve_tol=solve_tol,
      solve_maxiter=solve_maxiter,
      with_torque=with_torque,
  )
  make_brownian_step = getattr(apply_fn, 'make_brownian_step', None)
  if make_brownian_step is None:
    raise ValueError(
        "build_rpy_mobility did not provide make_brownian_step; the "
        "constrained RPY wrappers require constrained Brownian support.")
  return make_brownian_step(
      force_fn,
      kT=kT,
      dt=dt,
      integrator=integrator,
      torque_fn=torque_fn,
      mr_iters=mr_iters,
      lanczos_tol=lanczos_tol,
      return_residual=return_residual,
  )


def _constrained_real_position(brownian_state, fractional_coordinates: bool):
  """Cartesian positions from a constrained-stepper state."""
  if fractional_coordinates:
    box_matrix = brownian_state.rpy_state.real.box_matrix
    return space.transform(box_matrix, brownian_state.positions)
  return brownian_state.positions


def constrained_rpy(space_fns: Tuple[Callable, ...],
                    energy_or_force: Callable[..., Array],
                    dt: float,
                    kT: float,
                    *,
                    a: float,
                    eta: float,
                    xi: Optional[float] = None,
                    tol: Optional[float] = 1e-3,
                    n_particles: Optional[int] = None,
                    phi: Optional[float] = None,
                    t0: float = 0.0,
                    integrator: str = 'midpoint',
                    with_torque: bool = False,
                    torque_fn: Optional[Callable[..., Array]] = None,
                    fractional_coordinates: bool = True,
                    rcut: Optional[float] = None,
                    P: Optional[int] = None,
                    Mgrid: Optional[int] = None,
                    Mx: Optional[int] = None,
                    My: Optional[int] = None,
                    Mz: Optional[int] = None,
                    theta: Optional[float] = None,
                    dr_threshold: Optional[float] = None,
                    capacity_multiplier: float = 1.25,
                    disable_cell_list: bool = False,
                    neighbor_format=partition.NeighborListFormat.OrderedSparse,
                    extra_capacity: int = 0,
                    lattice_extent: Optional[int] = None,
                    lattice_extra: float = 0.0,
                    box_jump_threshold: Optional[float] = None,
                    real_space_mode: str = 'auto',
                    real_space_first: bool = True,
                    mr_iters: int = 50,
                    lanczos_tol: float = 1e-3,
                    solve_tol: float = 1e-3,
                    solve_maxiter: int = 50,
                    return_residual: bool = False) -> Simulator:
  """Stresslet-constrained RPY Brownian dynamics (free, unsheared).

  Free-diffusion counterpart of `constrained_rpy_with_shear`: rigid spheres
  evolve under the stresslet-constrained mobility `R_FU^{-1}` with the Fiore &
  Swan (2018) midpoint SDAE integrator. `energy_or_force` supplies the
  conservative interactions; pass `with_torque=True` (and optionally a
  `torque_fn`) to also evolve orientations under applied torques.

  The Ewald splitting `xi` and the grid parameters can be supplied explicitly,
  or left unset. If `xi is None`, the Fiore (2017) estimator
  (`hydro.estimate_rpy_params`) is run at the requested `tol` and fills `xi`
  plus any of `rcut`/`P`/`Mgrid`/`theta`/`lattice_extent` that are still `None`
  (explicit values are kept). Pass `n_particles` (and optionally `phi`) to use
  the cost-optimal `xi`; otherwise `xi` defaults to the `xi*a ~= 0.5` heuristic.

  Returns `(init_fn, apply_fn)`. `apply_fn(state)` advances one step; per-step
  solver/sampler diagnostics are not surfaced here (use
  `apply_fn.make_brownian_step` directly for the `info` dict). Neighbor-list
  overflow is observable at
  `state.brownian_state.rpy_state.real.neighbors.did_buffer_overflow`.
  """
  if len(space_fns) < 2:
    raise ValueError("space_fns must contain displacement and shift functions.")
  force_fn = quantity.canonicalize_force(energy_or_force)
  _dt = f32(dt)
  t0 = f32(t0)

  xi, rcut, P, Mgrid, theta, lattice_extent = _resolve_constrained_ewald_params(
      space_fns=space_fns, a=a, t0=float(t0), xi=xi, rcut=rcut, P=P,
      Mgrid=Mgrid, theta=theta, lattice_extent=lattice_extent, tol=tol,
      n_particles=n_particles, phi=phi)

  brownian_init_fn, step_fn = _build_constrained_brownian_stepper(
      space_fns=space_fns, a=a, xi=xi, eta=eta, kT=kT, dt=dt,
      force_fn=force_fn, integrator=integrator, torque_fn=torque_fn,
      with_torque=with_torque, mr_iters=mr_iters, lanczos_tol=lanczos_tol,
      solve_tol=solve_tol, solve_maxiter=solve_maxiter,
      return_residual=return_residual, rcut=rcut, P=P, Mgrid=Mgrid, Mx=Mx,
      My=My, Mz=Mz, theta=theta, fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold, capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list, neighbor_format=neighbor_format,
      extra_capacity=extra_capacity, lattice_extent=lattice_extent,
      lattice_extra=lattice_extra, box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode, real_space_first=real_space_first)

  def init_fn(key, R, **kwargs):
    inner = brownian_init_fn(jnp.asarray(R), key, **kwargs)
    real_position = _constrained_real_position(inner, fractional_coordinates)
    return ConstrainedRPYState(real_position=real_position,
                               brownian_state=inner,
                               time=t0)

  def apply_fn(state, **kwargs):
    next_inner, _ = step_fn(state.brownian_state, **kwargs)
    real_position = _constrained_real_position(next_inner,
                                               fractional_coordinates)
    time_next = t0 + _dt * next_inner.step.astype(_dt.dtype)
    return ConstrainedRPYState(real_position=real_position,
                               brownian_state=next_inner,
                               time=time_next)

  return init_fn, apply_fn


def constrained_rpy_with_shear(
    space_fns: Tuple[Callable, ...],
    energy_or_force: Callable[..., Array],
    dt: float,
    kT: float,
    *,
    a: float,
    eta: float,
    shear_vector_schedule: Optional[Callable[[Array], Sequence[Array]]] = None,
    xi: Optional[float] = None,
    tol: Optional[float] = 1e-3,
    n_particles: Optional[int] = None,
    phi: Optional[float] = None,
    shear_t_bounds: Optional[Tuple[float, float]] = None,
    t0: float = 0.0,
    remap: bool = True,
    integrator: str = 'midpoint',
    with_torque: bool = False,
    torque_fn: Optional[Callable[..., Array]] = None,
    fractional_coordinates: bool = True,
    rcut: Optional[float] = None,
    P: Optional[int] = None,
    Mgrid: Optional[int] = None,
    Mx: Optional[int] = None,
    My: Optional[int] = None,
    Mz: Optional[int] = None,
    theta: Optional[float] = None,
    dr_threshold: Optional[float] = None,
    capacity_multiplier: float = 1.25,
    disable_cell_list: bool = False,
    neighbor_format=partition.NeighborListFormat.OrderedSparse,
    extra_capacity: int = 0,
    lattice_extent: Optional[int] = None,
    lattice_extra: float = 0.0,
    box_jump_threshold: Optional[float] = None,
    real_space_mode: str = 'auto',
    real_space_first: bool = True,
    mr_iters: int = 50,
    lanczos_tol: float = 1e-3,
    solve_tol: float = 1e-3,
    solve_maxiter: int = 50,
    return_residual: bool = False,
    strain_schedule: Optional[space.IntegerShearSchedule] = None) -> Simulator:
  """Stresslet-constrained RPY Brownian dynamics with the shearing utilities.

  Couples the Fiore & Swan (2018) constrained midpoint SDAE stepper to the
  Lees-Edwards shear bookkeeping used by `rpy_with_shear`: each step the
  affine strain from `shear_vector_schedule` is reduced into `[-0.5, 0.5)` and
  the fractional positions are remapped accordingly, so the strain (and the
  neighbor-list cell size) stays bounded over arbitrarily long runs.

  `space_fns` must be the 3-tuple `(displacement, shift, box_of)` from
  `space.shearing`. `shear_vector_schedule(t) -> (gamma_xy, gamma_xz,
  gamma_yz)`; `None` is zero strain. Runtime time is step-based with
  `state.time = t0 + step * dt`.

  As in `constrained_rpy`, leaving `xi is None` triggers automatic
  Ewald-parameter estimation at the requested `tol` (filling any unset
  `rcut`/`P`/`Mgrid`/`theta`/`lattice_extent`). The shear schedule is passed to
  the estimator so the quadrature support accounts for the box deformation; with
  `remap=True` the strain is bounded and `shear_t_bounds` may be omitted.

  Stress diagnostics are not accumulated inside the integrator. The
  hydrodynamic particle stresslets are available at
  `state.brownian_state.stresslet` (orthonormal `(N, 5)`; convert with
  `hydro.stresslet_to_couplet`); derive the inter-particle stress externally
  with `rheo.make_pairwise_stress_fn`.

  Exact strain: pass `strain_schedule=space.integer_shear_schedule(rate, dt,
  step0=k0)` instead of `shear_vector_schedule`; see `rpy_with_shear`.

  Returns `(init_fn, apply_fn)`; `apply_fn(state)` advances one step.
  Neighbor-list overflow is observable at
  `state.brownian_state.rpy_state.real.neighbors.did_buffer_overflow`.
  """
  if len(space_fns) < 3:
    raise ValueError(
        "constrained_rpy_with_shear expects (displacement, shift, box_of) "
        "from space.shearing.")

  _, _, box_of = space_fns[:3]
  force_fn = quantity.canonicalize_force(energy_or_force)
  _dt = f32(dt)
  t0 = f32(t0)

  box = box_of(t=t0)
  dim = box.shape[0]

  _check_strain_schedule(strain_schedule, dt=dt, remap=remap,
                         name='constrained_rpy_with_shear',
                         float_schedule=shear_vector_schedule)
  sf_xy, sf_xz, sf_yz = _normalize_rpy_shear_vector_schedule(
      shear_vector_schedule)
  if strain_schedule is not None:
    # Only sizes the Ewald parameters: with remap=True the estimator bounds
    # the reduced strain by 1/2 and never evaluates the schedule.
    shear_vector_schedule = strain_schedule.as_shear_vector_schedule()

  xi, rcut, P, Mgrid, theta, lattice_extent = _resolve_constrained_ewald_params(
      space_fns=space_fns, a=a, t0=float(t0), xi=xi, rcut=rcut, P=P,
      Mgrid=Mgrid, theta=theta, lattice_extent=lattice_extent, tol=tol,
      n_particles=n_particles, phi=phi,
      shear_vector_schedule=shear_vector_schedule,
      shear_t_bounds=shear_t_bounds, shear_remap=remap)

  brownian_init_fn, step_fn = _build_constrained_brownian_stepper(
      space_fns=space_fns, a=a, xi=xi, eta=eta, kT=kT, dt=dt,
      force_fn=force_fn, integrator=integrator, torque_fn=torque_fn,
      with_torque=with_torque, mr_iters=mr_iters, lanczos_tol=lanczos_tol,
      solve_tol=solve_tol, solve_maxiter=solve_maxiter,
      return_residual=return_residual, rcut=rcut, P=P, Mgrid=Mgrid, Mx=Mx,
      My=My, Mz=Mz, theta=theta, fractional_coordinates=fractional_coordinates,
      dr_threshold=dr_threshold, capacity_multiplier=capacity_multiplier,
      disable_cell_list=disable_cell_list, neighbor_format=neighbor_format,
      extra_capacity=extra_capacity, lattice_extent=lattice_extent,
      lattice_extra=lattice_extra, box_jump_threshold=box_jump_threshold,
      real_space_mode=real_space_mode, real_space_first=real_space_first)

  def init_fn(key, R, **kwargs):
    shear_kwargs = dict(kwargs)
    curr_xy, curr_xz, curr_yz = _init_reduced_shear(
        sf_xy, sf_xz, sf_yz, t0, dim, remap, strain_schedule)
    shear_kwargs.update(_shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz))

    inner = brownian_init_fn(jnp.asarray(R), key, **shear_kwargs)
    real_position = _constrained_real_position(inner, fractional_coordinates)
    return ShearedConstrainedRPYState(real_position=real_position,
                                      brownian_state=inner,
                                      time=t0)

  def apply_fn(state, **kwargs):
    step_kwargs = dict(kwargs)
    inner = state.brownian_state

    prev_step = jnp.asarray(inner.step, dtype=jnp.int32)
    next_step = prev_step + jnp.int32(1)
    time_prev = t0 + _dt * prev_step.astype(_dt.dtype)
    time_next = t0 + _dt * next_step.astype(_dt.dtype)

    remapped, curr_xy, curr_xz, curr_yz = _step_reduced_shear_and_remap(
        inner.positions,
        sf_xy=sf_xy,
        sf_xz=sf_xz,
        sf_yz=sf_yz,
        time_prev=time_prev,
        time_next=time_next,
        dim=dim,
        remap=remap,
        fractional_coordinates=fractional_coordinates,
        strain_schedule=strain_schedule,
        prev_step=prev_step,
    )
    inner = dataclasses.replace(inner, positions=remapped)
    step_kwargs.update(_shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz))

    next_inner, _ = step_fn(inner, **step_kwargs)

    current_box = _current_box_from_reduced_shear(
        box_of, dim, curr_xy, curr_xz, curr_yz)
    if fractional_coordinates:
      real_position = space.transform(current_box, next_inner.positions)
    else:
      real_position = next_inner.positions

    return ShearedConstrainedRPYState(real_position=real_position,
                                      brownian_state=next_inner,
                                      time=time_next)

  return init_fn, apply_fn


# -----------------------------------------------------------------------------
# Fast Stokesian Dynamics Brownian integrators (Fiore & Swan 2019)
# -----------------------------------------------------------------------------
@dataclasses.dataclass
class StokesianDynamicsState:
  """State for free Fast Stokesian Dynamics Brownian dynamics.

  `sd_state` is the saddle solve's per-configuration state (neighbor lists +
  wave-space precompute + preconditioner). `positions` are fractional, with the
  Cartesian trajectory mirrored in `real_position`; `stresslet` is the last
  hydrodynamic particle stresslet `(N, 5)` orthonormal (expand with
  `hydro.stresslet_to_couplet`). `saddle_x0` is the previous step's saddle
  solution `(moments (N, 11), velocities (N, 6))`, threaded as the next
  solve's GMRES warm start (convergence-only). `time = t0 + step * dt`.
  `diagnostics` stores scalar acceptance/failure flags and numerical residuals;
  a failed step retains the physical state and latches `halted`.
  """
  real_position: Array
  positions: Array
  sd_state: Any
  stresslet: Array
  saddle_x0: Any
  rng: Array
  step: int
  time: float
  diagnostics: Any


@dataclasses.dataclass
class ShearedSDState:
  """State for Fast Stokesian Dynamics Brownian dynamics under shear.

  Mirrors `StokesianDynamicsState`; the Lees-Edwards remap of the fractional
  positions is applied each step before the Brownian stepper advances them, and
  `omega_inf` carries the ambient angular velocity `1/2 curl u^inf` (the affine
  spin) for downstream orientation tracking. `stresslet_main` is the main
  saddle-solve stresslet before the thermal-drift correction;
  `stresslet_brownian_drift` is that correction, and their sum is `stresslet`.
  """
  real_position: Array
  positions: Array
  sd_state: Any
  stresslet: Array
  stresslet_main: Array
  stresslet_brownian_drift: Array
  saddle_x0: Any
  omega_inf: Array
  rng: Array
  step: int
  time: float
  diagnostics: Any


@jit
def _sd_finish_attempt(previous, candidate, diagnostics):
  """Commit all physical state together, or retain it on numerical failure.

  Retaining the RNG avoids resampling rejected Brownian increments. Under
  shear the rollback also retains the original box, remap, and physical time.
  A halted state is latched: subsequent calls preserve its first failure.
  """
  diagnostics = dict(diagnostics)
  diagnostics['ever_failed'] |= previous.diagnostics['ever_failed']
  chosen = lax.cond(diagnostics['accepted'], lambda: candidate,
                    lambda: previous)
  return dataclasses.replace(chosen, diagnostics=diagnostics)


def _sd_halt_guard(attempt_fn):
  """Skip all numerical work after the first failed attempt, also inside scan."""
  @jit
  def guarded(state, **kwargs):
    return lax.cond(state.diagnostics['halted'], lambda s: s,
                    lambda s: attempt_fn(s, **kwargs), state)
  return guarded


def _sd_real_position(positions_frac, sd_state, fractional_coordinates,
                      box_matrix=None):
  """Cartesian positions from an SD saddle state."""
  if not fractional_coordinates:
    return positions_frac
  box = sd_state.rpy.real.box_matrix if box_matrix is None else box_matrix
  return space.transform(box, positions_frac)


def _sd_ambient_gradient(box_of, sf_xy, sf_xz, sf_yz, dim, time, dt):
  """Full ambient velocity gradient ``L = dH/dt . H^{-1}`` (Lees-Edwards).

  The strain *rates* are central finite differences of the raw schedule
  scalars, which are smooth across a Lees-Edwards remap; ``Hdot`` is then
  assembled analytically from the shear construction ``H[i,j] = base[i,j] +
  gamma_ij(t) * H[j,j]`` (the base box is constant, so ``Hdot[i,j] =
  gamma_dot_ij * H[j,j]``).  Never finite-difference the *boxes*: a ``box_of``
  built with ``remap=True`` reduces the strain into [-0.5, 0.5) internally, so
  a box difference straddling the wrap sees the O(1) branch jump and produces
  a catastrophic one-step ``L ~ -gamma_wrap / dt``.  ``L`` itself is
  branch-invariant (the reduced box is ``H . U`` with ``U`` a constant integer
  shear of the images, which cancels in ``Hdot . H^{-1}``), so inverting the
  reduced ``H`` is correct.
  """
  H = _current_box_from_reduced_shear(
      box_of, dim, sf_xy(time), sf_xz(time), sf_yz(time))
  def rate(sf):
    return (sf(time + 0.5 * dt) - sf(time - 0.5 * dt)) / dt
  Hdot = jnp.zeros_like(H)
  Hdot = Hdot.at[0, 1].set(rate(sf_xy) * H[1, 1])
  if dim >= 3:
    Hdot = Hdot.at[0, 2].set(rate(sf_xz) * H[2, 2])
    Hdot = Hdot.at[1, 2].set(rate(sf_yz) * H[2, 2])
  return Hdot @ jnp.linalg.inv(H)


def sd(space_fns: Tuple[Callable, ...],
       energy_or_force: Callable[..., Array],
       dt: float,
       kT: float,
       *,
       a: float,
       eta: float,
       xi: Optional[float] = None,
       tol: Optional[float] = 1e-3,
       n_particles: Optional[int] = None,
       phi: Optional[float] = None,
       t0: float = 0.0,
       with_torque: bool = False,
       torque_fn: Optional[Callable[..., Array]] = None,
       fractional_coordinates: bool = True,
       rcut: Optional[float] = None,
       P: Optional[int] = None,
       Mgrid: Optional[int] = None,
       theta: Optional[float] = None,
       lattice_extent: Optional[int] = None,
       drift_method: str = 'implicit',
       **sd_kwargs) -> Simulator:
  """Free Fast Stokesian Dynamics Brownian dynamics (no shear).

  Overdamped Euler--Maruyama with the full SD resistance
  ``R_FU = Bᵀ M⁻¹ B + R^nf_FU`` (near-field lubrication + far-field grand
  mobility), thermal noise from the positively-split fluctuation--dissipation
  square root, and an implicit directional thermal drift (centred RFD remains
  available via ``drift_method='rfd'``).  Set ``drift_method='none'`` to omit
  thermal drift for diagnostic comparisons while retaining Brownian noise.
  Free-diffusion counterpart of `sd_with_shear`.

  `energy_or_force` supplies the conservative interactions.  As in
  `constrained_rpy`, leaving `xi is None` triggers automatic Ewald-parameter
  estimation at the requested `tol` (pass `n_particles`/`phi` for the
  cost-optimal split).  Extra solver knobs (`gmres_tol`, `mr_iters`, `nf_iters`,
  `rfd_epsilon`, `preconditioner`, ...) pass through `sd_kwargs` to
  `hydro.build_sd_brownian_step`.

  Returns `(init_fn, apply_fn)`; `apply_fn(state)` advances one step.  The
  hydrodynamic stresslet is at `state.stresslet`.
  A numerical failure freezes the entire physical state, including RNG and time,
  and latches `state.diagnostics['halted']`. This is not a Python exception: inspect
  diagnostics after execution. There is no bypass. See the SD guide for
  failure-code bits and recovery guidance.
  """
  if len(space_fns) < 2:
    raise ValueError("space_fns must contain displacement and shift functions.")
  force_fn = quantity.canonicalize_force(energy_or_force)
  _dt = jnp.asarray(dt, dtype=hydro_sd.REAL_DTYPE)
  t0 = jnp.asarray(t0, dtype=hydro_sd.REAL_DTYPE)

  xi, rcut, P, Mgrid, theta, lattice_extent = _resolve_constrained_ewald_params(
      space_fns=space_fns, a=a, t0=float(t0), xi=xi, rcut=rcut, P=P,
      Mgrid=Mgrid, theta=theta, lattice_extent=lattice_extent, tol=tol,
      n_particles=n_particles, phi=phi)

  sd_init, step_fn = hydro_sd.build_sd_brownian_step(
      space_fns, a, eta, dt, kT, xi=xi, rcut=rcut, P=P, Mgrid=Mgrid,
      theta=theta, lattice_extent=lattice_extent,
      fractional_coordinates=fractional_coordinates,
      drift_method=drift_method, **sd_kwargs)

  def init_fn(key, R, **kwargs):
    q = jnp.asarray(R, dtype=hydro_sd.REAL_DTYPE)
    sd_state = sd_init(q, **kwargs)
    real_position = _sd_real_position(q, sd_state, fractional_coordinates)
    return StokesianDynamicsState(
        real_position=real_position, positions=q, sd_state=sd_state,
        stresslet=jnp.zeros((q.shape[0], 5), dtype=q.dtype),
        saddle_x0=(jnp.zeros((q.shape[0], 11), dtype=q.dtype),
                   jnp.zeros((q.shape[0], 6), dtype=q.dtype)),
        rng=key, step=jnp.array(0, dtype=jnp.int32), time=t0,
        diagnostics=hydro_sd.initial_step_diagnostics())

  def apply_fn(state, **kwargs):
    step_kwargs = dict(kwargs)
    key, subkey = random.split(state.rng)
    q = state.positions
    next_step = jnp.asarray(state.step, dtype=jnp.int32) + jnp.int32(1)
    time_next = t0 + _dt * next_step.astype(_dt.dtype)

    force = force_fn(q, **step_kwargs)
    torque = torque_fn(q, **step_kwargs) if (with_torque and torque_fn) else None
    q_new, S5, info = step_fn(
        state.sd_state, q, subkey, force=force, torque=torque,
        x0=state.saddle_x0)
    next_sd = info['next_state']
    real_position = _sd_real_position(q_new, next_sd, fractional_coordinates)
    candidate = StokesianDynamicsState(
        real_position=real_position, positions=q_new, sd_state=next_sd,
        stresslet=S5, saddle_x0=info['x0'], rng=key, step=next_step,
        time=time_next, diagnostics=state.diagnostics)
    return _sd_finish_attempt(
        state, candidate, info['diagnostics'])

  return init_fn, _sd_halt_guard(apply_fn)


def sd_with_shear(
    space_fns: Tuple[Callable, ...],
    energy_or_force: Callable[..., Array],
    dt: float,
    kT: float,
    *,
    a: float,
    eta: float,
    shear_vector_schedule: Optional[Callable[[Array], Sequence[Array]]] = None,
    xi: Optional[float] = None,
    tol: Optional[float] = 1e-3,
    n_particles: Optional[int] = None,
    phi: Optional[float] = None,
    shear_t_bounds: Optional[Tuple[float, float]] = None,
    t0: float = 0.0,
    remap: bool = True,
    with_torque: bool = False,
    torque_fn: Optional[Callable[..., Array]] = None,
    fractional_coordinates: bool = True,
    rcut: Optional[float] = None,
    P: Optional[int] = None,
    Mgrid: Optional[int] = None,
    theta: Optional[float] = None,
    lattice_extent: Optional[int] = None,
    drift_method: str = 'implicit',
    strain_schedule: Optional[space.IntegerShearSchedule] = None,
    **sd_kwargs) -> Simulator:
  """Fast Stokesian Dynamics Brownian dynamics with the shearing utilities.

  Couples the Fiore & Swan (2019) overdamped SD Brownian step to the
  Lees-Edwards shear bookkeeping used by `rpy_with_shear` /
  `constrained_rpy_with_shear`: each step the affine strain from
  `shear_vector_schedule` is reduced into `[-0.5, 0.5)` and the fractional
  positions are remapped, so the strain (and the neighbor-list cell size) stays
  bounded over arbitrarily long runs.  The ambient flow is *driven by the
  schedule*: the full velocity gradient `L = dH/dt . H^{-1}` is derived from the
  strain rate and supplied to the solve (its symmetric part is the imposed
  rate-of-strain `E^inf` in the resistance RHS; the full `L` drives the
  background-flow add-back `u^inf = L . r`, with ambient spin in
  `state.omega_inf`).

  `space_fns` must be the 3-tuple `(displacement, shift, box_of)` from
  `space.shearing`.  `shear_vector_schedule(t) -> (gamma_xy, gamma_xz,
  gamma_yz)`; `None` is zero strain.  As in `constrained_rpy_with_shear`,
  leaving `xi is None` triggers automatic Ewald-parameter estimation at `tol`
  (the schedule is passed to the estimator so the quadrature support accounts
  for the box deformation; with `remap=True`, `shear_t_bounds` may be omitted).
  Set ``drift_method='none'`` to retain deterministic motion, shear, and
  Brownian noise while omitting thermal drift for diagnostic comparisons.
  Extra solver knobs pass through `sd_kwargs` to `hydro.build_sd_brownian_step`.

  Exact strain: pass `strain_schedule=space.integer_shear_schedule(rate, dt,
  step0=k0)` instead of `shear_vector_schedule`; see `rpy_with_shear`. The
  ambient gradient then uses the exact rate (`L[0, 1] = rate`) instead of a
  finite difference of the float32 strain.

  Returns `(init_fn, apply_fn)`; `apply_fn(state)` advances one step.  The
  hydrodynamic stresslet is at `state.stresslet`; neighbor-list overflow is
  observable in `state.diagnostics`, along with solve and sampler failures.
  Numerical failure retains the entire previous state,
  including the shear remap, box, RNG and physical time. Inspect
  `state.diagnostics['halted']` after execution; no Python exception is raised.
  There is no bypass or automatic retry.
  """
  if len(space_fns) < 3:
    raise ValueError(
        "sd_with_shear expects (displacement, shift, box_of) from "
        "space.shearing.")
  _, _, box_of = space_fns[:3]
  force_fn = quantity.canonicalize_force(energy_or_force)
  _dt = jnp.asarray(dt, dtype=hydro_sd.REAL_DTYPE)
  t0 = jnp.asarray(t0, dtype=hydro_sd.REAL_DTYPE)

  box = box_of(t=t0)
  dim = box.shape[0]

  _check_strain_schedule(strain_schedule, dt=dt, remap=remap,
                         name='sd_with_shear',
                         float_schedule=shear_vector_schedule)
  sf_xy, sf_xz, sf_yz = _normalize_rpy_shear_vector_schedule(
      shear_vector_schedule)
  if strain_schedule is not None:
    # Only sizes the Ewald parameters (see constrained_rpy_with_shear).
    shear_vector_schedule = strain_schedule.as_shear_vector_schedule()

  xi, rcut, P, Mgrid, theta, lattice_extent = _resolve_constrained_ewald_params(
      space_fns=space_fns, a=a, t0=float(t0), xi=xi, rcut=rcut, P=P,
      Mgrid=Mgrid, theta=theta, lattice_extent=lattice_extent, tol=tol,
      n_particles=n_particles, phi=phi,
      shear_vector_schedule=shear_vector_schedule,
      shear_t_bounds=shear_t_bounds, shear_remap=remap)

  sd_init, step_fn = hydro_sd.build_sd_brownian_step(
      space_fns, a, eta, dt, kT, xi=xi, rcut=rcut, P=P, Mgrid=Mgrid,
      theta=theta, lattice_extent=lattice_extent,
      fractional_coordinates=fractional_coordinates,
      drift_method=drift_method, **sd_kwargs)

  def init_fn(key, R, **kwargs):
    shear_kwargs = dict(kwargs)
    curr_xy, curr_xz, curr_yz = _init_reduced_shear(
        sf_xy, sf_xz, sf_yz, t0, dim, remap, strain_schedule)
    shear_kwargs.update(_shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz))

    q = jnp.asarray(R, dtype=hydro_sd.REAL_DTYPE)
    sd_state = sd_init(q, **shear_kwargs)
    box0 = _current_box_from_reduced_shear(box_of, dim, curr_xy, curr_xz,
                                           curr_yz)
    real_position = _sd_real_position(q, sd_state, fractional_coordinates, box0)
    return ShearedSDState(
        real_position=real_position, positions=q, sd_state=sd_state,
        stresslet=jnp.zeros((q.shape[0], 5), dtype=q.dtype),
        stresslet_main=jnp.zeros((q.shape[0], 5), dtype=q.dtype),
        stresslet_brownian_drift=jnp.zeros((q.shape[0], 5), dtype=q.dtype),
        saddle_x0=(jnp.zeros((q.shape[0], 11), dtype=q.dtype),
                   jnp.zeros((q.shape[0], 6), dtype=q.dtype)),
        omega_inf=jnp.zeros((3,), dtype=q.dtype),
        rng=key, step=jnp.array(0, dtype=jnp.int32), time=t0,
        diagnostics=hydro_sd.initial_step_diagnostics())

  def apply_fn(state, **kwargs):
    step_kwargs = dict(kwargs)
    key, subkey = random.split(state.rng)
    prev_step = jnp.asarray(state.step, dtype=jnp.int32)
    next_step = prev_step + jnp.int32(1)
    time_prev = t0 + _dt * prev_step.astype(_dt.dtype)
    time_next = t0 + _dt * next_step.astype(_dt.dtype)

    q, curr_xy, curr_xz, curr_yz = _step_reduced_shear_and_remap(
        state.positions,
        sf_xy=sf_xy, sf_xz=sf_xz, sf_yz=sf_yz,
        time_prev=time_prev, time_next=time_next,
        dim=dim, remap=remap, fractional_coordinates=fractional_coordinates,
        strain_schedule=strain_schedule, prev_step=prev_step)
    shear = _shear_kwargs_from_dim(dim, curr_xy, curr_xz, curr_yz)

    force = force_fn(q, **{**step_kwargs, **shear})
    torque = (torque_fn(q, **{**step_kwargs, **shear})
              if (with_torque and torque_fn) else None)

    # Ambient velocity gradient driven by the schedule strain rate at this step.
    if strain_schedule is None:
      L_inf = _sd_ambient_gradient(box_of, sf_xy, sf_xz, sf_yz, dim,
                                   time_next, _dt)
    else:
      L_inf = _schedule_velocity_gradient(
          _current_box_from_reduced_shear(box_of, dim, curr_xy, curr_xz,
                                          curr_yz),
          strain_schedule.strain_rate, dim)
    E_inf = 0.5 * (L_inf + L_inf.T)

    q_new, S5, info = step_fn(
        state.sd_state, q, subkey, force=force, torque=torque,
        E_inf=E_inf, L_inf=L_inf, x0=state.saddle_x0, **shear)
    next_sd = info['next_state']

    box = _current_box_from_reduced_shear(box_of, dim, curr_xy, curr_xz,
                                          curr_yz)
    real_position = _sd_real_position(q_new, next_sd, fractional_coordinates,
                                      box)
    candidate = ShearedSDState(
        real_position=real_position, positions=q_new, sd_state=next_sd,
        stresslet=S5, stresslet_main=info['S5_main'],
        stresslet_brownian_drift=info['S5_drift'],
        saddle_x0=info['x0'], omega_inf=info['Omega_inf'][0],
        rng=key, step=next_step, time=time_next, diagnostics=state.diagnostics)
    return _sd_finish_attempt(
        state, candidate, info['diagnostics'])

  return init_fn, _sd_halt_guard(apply_fn)


"""Experimental Simulations.


Below are simulation environments whose implementation is somewhat
experimental / preliminary. These environments might not be as ergonomic
as the more polished environments above.
"""


@dataclasses.dataclass
class SwapMCState:
  """A struct containing state information about a Hybrid Swap MC simulation.

  Attributes:
    md: A NVTNoseHooverState containing continuous molecular dynamics data.
    sigma: An `[n,]` array of particle radii.
    key: A JAX PRGNKey used for random number generation.
    neighbor: A NeighborList for the system.
  """
  md: NVTNoseHooverState
  sigma: Array
  key: Array
  neighbor: partition.NeighborList


# pytype: disable=wrong-arg-count
# pytype: disable=wrong-keyword-args
def hybrid_swap_mc(space_fns: space.Space,
                   energy_fn: Callable[[Array, Array], Array],
                   neighbor_fn: partition.NeighborFn,
                   dt: float,
                   kT: float,
                   t_md: float,
                   N_swap: int,
                   sigma_fn: Optional[Callable[[Array], Array]]=None
                   ) -> Simulator:
  """Simulation of Hybrid Swap Monte-Carlo.

  This code simulates the hybrid Swap Monte Carlo algorithm introduced in
  Berthier et al. [#berthier]_
  Here an NVT simulation is performed for `t_md` time and then `N_swap` MC
  moves are performed that swap the radii of randomly chosen particles. The
  random swaps are accepted with Metropolis-Hastings step. Each call to the
  step function runs molecular dynamics for `t_md` and then performs the swaps.

  Note that this code doesn't feature some of the convenience functions in the
  other simulations. In particular, there is no support for dynamics keyword
  arguments and the energy function must be a simple callable of two variables:
  the distance between adjacent particles and the diameter of the particles.
  If you want support for a better notion of potential or dynamic keyword
  arguments, please file an issue!

  Args:
    space_fns: A tuple of a displacement function and a shift function defined
      in `space.py`.
    energy_fn: A function that computes the energy between one pair of
      particles as a function of the distance between the particles and the
      diameter. This function should not have been passed to `smap.xxx`.
    neighbor_fn: A function to construct neighbor lists outlined in
      `partition.py`.
    dt: The timestep used for the continuous time MD portion of the simulation.
    kT: The temperature of heat bath that the system is coupled to during MD.
    t_md: The time of each MD block.
    N_swap: The number of swapping moves between MD blocks.
    sigma_fn: An optional function for combining radii if they are to be
      non-additive.

  Returns:
    See above.

  .. rubric:: References
  .. [#berthier] L. Berthier, E. Flenner, C. J. Fullerton, C. Scalliet, and M. Singh.
    "Efficient swap algorithms for molecular dynamics simulations of
    equilibrium supercooled liquids", J. Stat. Mech. (2019) 064004
  """
  displacement_fn, shift_fn = space_fns
  metric_fn = space.metric(displacement_fn)
  nbr_metric_fn = space.map_neighbor(metric_fn)

  md_steps = int(t_md // dt)

  # Canonicalize the argument names to be dr and sigma.
  wrapped_energy_fn = lambda dr, sigma: energy_fn(dr, sigma)
  if sigma_fn is None:
    sigma_fn = lambda si, sj: 0.5 * (si + sj)
  nbr_energy_fn = smap.pair_neighbor_list(wrapped_energy_fn,
                                          metric_fn,
                                          sigma=sigma_fn)

  nvt_init_fn, nvt_step_fn = nvt_nose_hoover(nbr_energy_fn,
                                             shift_fn,
                                             dt,
                                             kT=kT,
                                             chain_length=3)
  def init_fn(key, position, sigma, nbrs=None):
    key, sim_key = random.split(key)
    nbrs = neighbor_fn(position, nbrs)  # pytype: disable=wrong-arg-count
    md_state = nvt_init_fn(sim_key, position, neighbor=nbrs, sigma=sigma)
    return SwapMCState(md_state, sigma, key, nbrs)  # pytype: disable=wrong-arg-count

  def md_step_fn(i, state):
    md, sigma, key, nbrs = dataclasses.unpack(state)
    md = nvt_step_fn(md, neighbor=nbrs, sigma=sigma)  # pytype: disable=wrong-keyword-args
    nbrs = neighbor_fn(md.position, nbrs)
    return SwapMCState(md, sigma, key, nbrs)  # pytype: disable=wrong-arg-count

  def swap_step_fn(i, state):
    md, sigma, key, nbrs = dataclasses.unpack(state)

    N = md.position.shape[0]

    # Swap a random pair of particle radii.
    key, particle_key, accept_key = random.split(key, 3)
    ij = random.randint(particle_key, (2,), jnp.array(0), jnp.array(N))
    new_sigma = sigma.at[ij].set([sigma[ij[1]], sigma[ij[0]]])

    # Collect neighborhoods around the two swapped particles.
    nbrs_ij = nbrs.idx[ij]
    R_ij = md.position[ij]
    R_neigh = md.position[nbrs_ij]

    sigma_ij = sigma[ij][:, None]
    sigma_neigh = sigma[nbrs_ij]

    new_sigma_ij = new_sigma[ij][:, None]
    new_sigma_neigh = new_sigma[nbrs_ij]

    dR = nbr_metric_fn(R_ij, R_neigh)

    # Compute the energy before the swap.
    energy = energy_fn(dR, sigma_fn(sigma_ij, sigma_neigh))
    energy = jnp.sum(energy * (nbrs_ij < N))

    # Compute the energy after the swap.
    new_energy = energy_fn(dR, sigma_fn(new_sigma_ij, new_sigma_neigh))
    new_energy = jnp.sum(new_energy * (nbrs_ij < N))

    # Accept or reject with a metropolis probability.
    p = random.uniform(accept_key, ())
    accept_prob = jnp.minimum(1, jnp.exp(-(new_energy - energy) / kT))
    sigma = jnp.where(p < accept_prob, new_sigma, sigma)

    return SwapMCState(md, sigma, key, nbrs)  # pytype: disable=wrong-arg-count

  def block_fn(state):
    state = lax.fori_loop(0, md_steps, md_step_fn, state)
    state = lax.fori_loop(0, N_swap, swap_step_fn, state)
    return state

  return init_fn, block_fn
# pytype: enable=wrong-arg-count
# pytype: enable=wrong-keyword-args


def temp_rescale(energy_or_force_fn: Callable[..., Array],
                 shift_fn: ShiftFn,
                 dt: float,
                 kT: float,
                 window: float,
                 fraction: float,
                 **sim_kwargs) -> Simulator:
  """Simulation using explicit velocity rescaling.

  Rescale the velocities of atoms explicitly so that the desired temperature is
  reached.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    window: Floating point number specifying the temperature window outside which 
      rescaling is performed. Measured in units of `kT`.
    fraction: Floating point number which determines the amount of rescaling 
      applied to the velocities. Takes values from 0.0-1.0.
  Returns:
    See above.

  .. rubric:: References
  .. [#berendsen84] Woodcock, L. V.
    "ISOTHERMAL MOLECULAR DYNAMICS CALCULATIONS FOR LIQUID SALTS."
    Chem. Phys. Lett. 1971, 10, 257–261.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def velocity_rescale(state, window, fraction, kT):
    """Rescale the momentum if the the difference between current and target
    temperature is more than the window"""
    kT_current = temperature(state)
    cond = jnp.abs(kT_current - kT) > window
    kT_target = kT_current - fraction*(kT_current - kT)
    lam = jnp.where(cond, jnp.sqrt(kT_target / kT_current), 1)
    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum = new_momentum)

  def init_fn(key, R, mass=f32(1.0), **kwargs):
    # Reuse the NVEState dataclass
    state = NVEState(R, None, force_fn(R, **kwargs), mass)
    state = canonicalize_mass(state)
    return initialize_momenta(state, key, kT)

  def apply_fn(state, **kwargs):
    state = velocity_rescale(state, window, fraction, kT)
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state
  return init_fn, apply_fn


def temp_berendsen(energy_or_force_fn: Callable[..., Array],
                   shift_fn: ShiftFn,
                   dt: float,
                   kT: float,
                   tau: float,
                   **sim_kwargs) -> Simulator:
  """Simulation using the Berendsen thermostat.

  Berendsen (weak coupling) thermostat rescales the velocities of atoms such
  that the desired temperature is reached. This rescaling is performed at each
  timestep (dt) and the rescaling factor is calculated using
  Eq.10 Berendsen et al. [#berendsen84]_.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    tau: A floating point number determining how fast the temperature
      is relaxed during the simulation. Measured in units of `dt`.
  Returns:
    See above.

  .. rubric:: References
  .. [#berendsen84] H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren, A. DiNola, J. R. Haak.
    "Molecular dynamics with coupling to an external bath."
    J. Chem. Phys. 15 October 1984; 81 (8): 3684-3690.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def berendsen_update(state, tau, kT, dt):
    """Rescaling the momentum of the particle by the factor lam."""
    _kT = temperature(state)
    lam = jnp.sqrt(1 + ((dt/tau) * ((kT/_kT) - 1)))
    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum=new_momentum)

  def init_fn(key, R, mass=f32(1.0), **kwargs):
    # Reuse the NVEState dataclass
    state = NVEState(R, None, force_fn(R, **kwargs), mass)
    state = canonicalize_mass(state)
    return initialize_momenta(state, key, kT)

  def apply_fn(state, **kwargs):
    state = berendsen_update(state, tau, kT, dt)
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state
  return init_fn, apply_fn


def nvk(energy_or_force_fn: Callable[..., Array],
        shift_fn: ShiftFn,
        dt: float,
        kT: float,
        **sim_kwargs) -> Simulator:
  """Simulation in the NVK (isokinetic) ensemble using the Gaussian thermostat.

  Samples from the isokinetic ensemble in which the number of particles (N),
  the system volume (V), and the kinetic energy (K) are held constant. A 
  Gaussian thermostat is used for the integration and the kinetic energy is 
  held constant during the simulation. The implementation follows the steps 
  described in [#minary2003]_ and [#zhang97]_. See section 4(B) equation 
  4.12-4.17 in [#minary2003]_ for detailed description.     

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
  Returns:
    See above.

  .. rubric:: References
  .. [#minary2003] Minary, Peter and Martyna, Glenn J. and Tuckerman, Mark E.
    "Algorithms and novel applications based on the isokinetic ensemble. I. 
    Biophysical and path integral molecular dynamics"
    J. Chem. Phys., Vol. 118, No. 6, 8 February 2003.
  .. [#zhang97] Zhang, Fei.
    "Operator-splitting integrators for constant-temperature molecular dynamics"
    J. Chem. Phys. 106, 6102–6106 (1997).
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)
  dt_2 = f32(dt / 2)

  def momentum_update(state, KE):
    # eps to avoid edge cases when forces are zero
    eps = 1e-16

    # Equation 4.13 to compute a and b
    update_fn = (lambda f, p, m: f * p / m)
    a = util.high_precision_sum(update_fn(state.force, state.momentum, state.mass)) + eps
    b = util.high_precision_sum(update_fn(state.force, state.force, state.mass)) + eps
    a /= (2.0 * KE)
    b /= (2.0 * KE)

    # Equation 4.12 to compute s(t) and s_dot(t)
    b_sqrt = jnp.sqrt(b)
    s_t = ((a / b) * (jnp.cosh(dt_2 * b_sqrt) - 1.0)) + jnp.sinh(dt_2 * b_sqrt) / b_sqrt
    s_dot_t = (b_sqrt * (a / b) * jnp.sinh(dt_2 * b_sqrt)) + jnp.cosh(dt_2 * b_sqrt)

    # Get the new momentum using Equation 4.15  
    new_momentum = tree_map(lambda p, f, s, sdot: (p + f * s) / sdot,
                            state.momentum,
                            state.force,
                            s_t,
                            s_dot_t)
    return state.set(momentum=new_momentum)

  def position_update(state, shift_fn, **kwargs):
    if isinstance(shift_fn, Callable):
      shift_fn = tree_map(lambda r: shift_fn, state.position)
    # Get the new positions using Equation 4.16 (Should read r = r + dt * p / m)
    new_position = tree_map(lambda s_fn, r, v: s_fn(r, dt * v, **kwargs),
                            shift_fn,
                            state.position,
                            state.velocity)
    return state.set(position=new_position)

  def init_fn(key, R, mass=f32(1.0), **kwargs):
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    # Reuse the NVEState dataclass
    state = NVEState(R, None, force_fn(R, **kwargs), mass)
    state = canonicalize_mass(state)
    return initialize_momenta(state, split, _kT)

  def apply_fn(state, **kwargs):
    _KE = kinetic_energy(state)
    state = momentum_update(state, _KE)
    state = position_update(state, shift_fn)
    state = state.set(force=force_fn(state.position, **kwargs))
    state = momentum_update(state, _KE)
    return state
  return init_fn, apply_fn


def temp_csvr(energy_or_force_fn: Callable[..., Array],
              shift_fn: ShiftFn,
              dt: float,
              kT: float,
              tau: float,
              **sim_kwargs) -> Simulator:
  """Simulation using the canonical sampling through velocity rescaling (CSVR) thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. CSVR
  algorithmn samples the canonical distribution by rescaling the velocities
  by a appropritely chosen random factor. At each timestep (dt) the rescaling
  takes place and the rescaling factor is calculated using
  A7 Bussi et al. [#bussi2007]_. CSVR updates to the velocity are stochastic in
  nature and unlike the Berendsen thermostat it samples the true canonical
  distribution [#Braun2018]_.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    tau: A floating point number determining how fast the temperature
      is relaxed during the simulation. Measured in units of `dt`.
  Returns:
    See above.

  .. rubric:: References
  .. [#bussi2007] Bussi G, Donadio D, Parrinello M.
    "Canonical sampling through velocity rescaling."
    The Journal of chemical physics, 126(1), 014101.
  .. [#Braun2018] Efrem Braun, Seyed Mohamad Moosavi, and Berend Smit.
    "Anomalous Effects of Velocity Rescaling Algorithms: The Flying Ice Cube Effect Revisited."
    Journal of Chemical Theory and Computation 2018 14 (10), 5262-5272.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def sum_noises(state, key):
    """Sum of N independent gaussian noises squared.
    Adapted from https://github.com/GiovanniBussi/StochasticVelocityRescaling
    For more details see Eq.A7 Bussi et al. [#bussi2007]_"""
    dof = quantity.count_dof(state.position) - 1
    _dtype = state.position.dtype

    if dof == 0:
      """If there are no terms return zero."""
      return 0

    elif dof == 1:
      """For a single noise term, directly calculate the square of the Gaussian
      noise value."""
      rr = random.normal(key, dtype=_dtype)
      return rr * rr

    elif dof % 2 == 0:
      """For an even number of noise terms, use the gamma-distributed random
      number generator"""
      return 2.0 * random.gamma(key, dof // 2, dtype=_dtype)

    else:
      """For an odd number of noise terms, sum two terms: one from the
      gamma-distributed generator and another from the square of a
      Gaussian-distributed random number."""
      rr = random.normal(key, dtype=_dtype)
      return 2.0 * random.gamma(key, (dof - 1) // 2, dtype=_dtype) + (rr * rr)

  def csvr_update(state, tau, kT, dt):
    """Update the momentum by an scaling factor as described by
    Eq.A7 Bussi et al. [#bussi2007]_"""
    key, split = random.split(state.rng)
    dof = quantity.count_dof(state.position)

    _kT = temperature(state)

    KE_old = dof * _kT / 2
    KE_new = dof * kT / 2

    r1 = random.normal(key, dtype=state.position.dtype)
    r2 = sum_noises(state, key)

    c1 = jnp.exp(-dt / tau)
    c2 = (1 - c1) * KE_new / KE_old / dof

    scale = c1 + (c2*((r1 * r1) + r2)) + (2 * r1 * jnp.sqrt(c1 * c2))
    lam = jnp.sqrt(scale)

    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum=new_momentum, rng=key)

  def init_fn(key, R, mass=f32(1.0), **kwargs):
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    # Reuse the NVTLangevinState dataclass
    state = NVTLangevinState(R, None, force_fn(R, **kwargs), mass, key)
    state = canonicalize_mass(state)
    return initialize_momenta(state, split, _kT)

  def apply_fn(state, **kwargs):
    state = csvr_update(state, tau, kT, dt)
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state
  return init_fn, apply_fn


@dataclasses.dataclass
class HardSphereBrownianState:
  """State for hard-sphere Brownian dynamics.

  Attributes:
    position: The current position of the particles.
    mobility: The mobility of particles.
    rng: Key for random number generation.
    time: Current simulation time.
    stress: Collisional stress tensor from hard-sphere constraints at the
      latest step (shape [dim, dim], excludes ideal term).
    collided: Boolean mask of particles that collided during the latest step.
    step: Integer step counter (jnp.int32 scalar).
    integrator_position: Alias for position, for compatibility with shared
      shear-time utilities.
  """
  position: Array
  mobility: Array
  rng: Array
  time: float
  stress: Array
  collided: Array
  reached_max_collision_loops: Array
  step: Array
  integrator_position: Array


def _hard_sphere_collisional_stress_dyad(r_contact: Array,
                                         delta_j: Array) -> Array:
  """Return the manuscript dyad r_c ⊗ ΔJ for a hard-sphere contact event."""
  return jnp.einsum('i,j->ij', r_contact, delta_j)


def brownian_hard_sphere(energy_or_force_fn: Callable[..., Array],
                         displacement_fn: space.DisplacementFn,
                         shift_fn: ShiftFn,
                         dt: float,
                         kT: float = 1.0,
                         diameter: Union[float, Array] = 2.0,
                         mobility: Union[float, Array] = 1.0,
                         max_collision_loops: int = 1e7,
                         event_time_tol: Optional[float] = None,
                         shear_schedule: Union[Callable[[Array], Array], Dict[str, Callable[[Array], Array]], None] = None,
                         t0: float = 0.0,
                         fractional_coordinates: bool = True,
                         remap: bool = True,
                         box: Optional[Box] = None,
                         box_fn: Optional[Callable[..., Box]] = None,
                         strain_schedule: Optional[space.IntegerShearSchedule] = None
                         ) -> Simulator:
  """Hard-sphere Brownian dynamics via Strating's event-driven method under shear.

  Args:
    energy_or_force_fn: Function to calculate soft energy or force.
    displacement_fn: Function to compute displacements. See 'space' module.
    shift_fn: Function to shift positions. See 'space' module.
    dt: Time step. In units of a^2/D.
    kT: Thermal energy. Defaults to 1.0.
    diameter: Hard sphere diameter (sigma). Can be a scalar or a per-particle
      array with shape ``[N]`` or ``[N, 1]``. Pair contacts use
      ``sigma_ij = 0.5 * (sigma_i + sigma_j)``. Defaults to 2.0.
    mobility: Mobility coefficient. Defaults to 1.0. Viscosity 1/6pi then.
    max_collision_loops: Safety cap on collision events per step. Defaults to 1e7.
    event_time_tol: Absolute tolerance for treating near-zero collision times
      as immediate events (to avoid zero-time stalls). If None, defaults to
      1e-9 and is capped by `dt`.
    shear_schedule: Shear schedule function or dict. See `space.shearing` for more details.
    t0: Initial time. Defaults to 0.0.
    fractional_coordinates: If True, positions are fractional coordinates in [0, 1).
    remap: If True, use reduced shear (gamma in [-0.5, 0.5)) and remap coords at
      half-integer crossings when using fractional positions.
    strain_schedule: Optional exact schedule from
      `space.integer_shear_schedule(rate, dt, step0=k0)`, used instead of
      `shear_schedule` (which must then be None). The flip count and reduced
      strain at the start of each step come from integer arithmetic on the
      global step `k0 + state.step`, the strain rate is exact, and the remap
      time within the step is computed from the reduced strain.
    box: Optional constant box used to compute the collisional stress tensor.
    box_fn: Optional callable returning the box (e.g. `box_of` from
      `space.shearing`). If provided, stress is normalized by the box volume.
      Note: if you pass a `neighbor` kwarg to `apply_fn`, it may be `Dense`,
      `Sparse`, or `OrderedSparse` (from `partition.neighbor_list`).
      Time-dependent displacement (e.g., shear) is supported; all neighbor
      list formats use the global pair-time recomputation path.
      Important: when `neighbor` is provided, collisions are checked only for
      the listed pairs; to guarantee no overlaps, ensure the neighbor list's
      cutoff/skin is large enough to include any pair that could reach contact
      within one `dt` (or omit `neighbor` to check all pairs).

  Returns:
    A pair `(init_fn, apply_fn)`.

  Notes:
    - If `fractional_coordinates=True`, positions are stored in fractional
      coordinates in `[0, 1)^d`, but displacements / forces / velocities are
      in real space.
    - Within each `dt`, the Brownian increment is interpreted as a constant
      peculiar velocity (Strating), and overlaps are removed by processing
      pairwise hard-sphere reflection events in temporal order using the total
      relative velocity (peculiar + affine-from-shear).
    - For polydisperse hard spheres this is an overdamped Brownian extension
      of Strating's equal-sphere reflection idea: inertia is absent, Newtonian
      momentum is not conserved, and the normal collision correction is split
      by mobility. Hard-core geometry is controlled only by `diameter`, while
      overdamped transport / collision splitting is controlled only by
      `mobility`.
    - With `space.shearing(..., remap=True)`, reduced shear is discontinuous at
      half-integer gamma. When using fractional coordinates, the corresponding
      unimodular coordinate remap must be applied at the crossing time to keep
      real-space trajectories continuous and avoid missed collisions.
    - The returned state includes `stress`, the collisional hard-sphere stress
      over the last step computed from the manuscript event-weighted estimator
        σ = -(1 / (V dt)) Σ (r_c ⊗ ΔJ_event),
      with ``ΔJ_event = ΔX_event / μ`` and
      ``ΔX_event = Δv_i * (dt - t_event)`` for scalar positive mobility ``μ``.
      Here ``r_c = sigma_ij * n`` is the pair contact vector and ``Δv_i`` is
      the collision-induced jump in the peculiar velocity of one particle.
      This collisional observable is currently implemented only for scalar
      positive mobility. If no `box`/`box_fn` is provided, collisional stress
      is disabled and `stress` is returned as zeros.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  input_dt = jnp.asarray(dt)
  use_x64 = bool(jax.config.read('jax_enable_x64'))
  work_dtype = jnp.float64 if use_x64 else input_dt.dtype
  dt = jnp.asarray(dt, dtype=work_dtype)
  kT = jnp.asarray(kT, dtype=work_dtype)
  diameter = jnp.asarray(diameter, dtype=work_dtype)
  diameter_np = np.asarray(diameter)
  t0 = jnp.asarray(t0, dtype=work_dtype)

  if diameter_np.ndim not in (0, 1, 2):
    raise ValueError(
      'Expected diameter to be a scalar or an array with shape [N] or [N, 1]. '
      f'Found ndim={diameter_np.ndim}.'
    )
  if diameter_np.ndim == 2 and diameter_np.shape[1] != 1:
    raise ValueError(
      'Expected diameter to be a scalar or an array with shape [N] or [N, 1]. '
      f'Found shape={diameter_np.shape}.'
    )
  if not np.all(np.isfinite(diameter_np)):
    raise ValueError('Expected diameter to contain only finite values.')
  if np.any(diameter_np <= 0):
    raise ValueError('Expected diameter to be strictly positive.')
 
  if box is not None and box_fn is not None:
    raise ValueError(
        "brownian_hard_sphere: specify at most one of box and box_fn.")

  if box is not None:
    box_const = jnp.asarray(box)

    def _box_at_time(**kwargs):
      return box_const
  else:
    _box_at_time = box_fn

  _check_strain_schedule(strain_schedule, dt=dt, remap=remap,
                         name='brownian_hard_sphere',
                         float_schedule=shear_schedule)
  sf_xy, sf_xz, sf_yz = _normalize_shear_schedule(shear_schedule)
  shear_at = _make_shear_at(sf_xy, sf_xz, sf_yz)

  def _c(x):
    return jnp.asarray(x, dtype=work_dtype)

  def _affine_velocity(R, g_dot_xy, g_dot_xz, g_dot_yz):
    """Affine velocity u(R) for simple shear in 2D/3D."""
    dim = R.shape[-1]
    vx = g_dot_xy * R[..., 1]
    if dim == 2:
      zeros = jnp.zeros_like(vx)
      return jnp.stack([vx, zeros], axis=-1)
    vz = R[..., 2]
    vx = vx + g_dot_xz * vz
    vy = g_dot_yz * vz
    zeros = jnp.zeros_like(vx)
    return jnp.stack([vx, vy, zeros], axis=-1)

  def _affine_relative_velocity(dr, g_dot_xy, g_dot_xz, g_dot_yz):
    """Relative affine velocity u_i - u_j expressed via separation dr = r_i - r_j."""
    return _affine_velocity(dr, g_dot_xy, g_dot_xz, g_dot_yz)

  def _canonicalize_particle_diameter(n_particles, dtype):
    """Return per-particle hard-sphere diameters as a vector of shape [N]."""
    if diameter_np.ndim == 0:
      sigma = jnp.full((n_particles,), jnp.asarray(diameter, dtype=dtype))
    elif diameter_np.ndim == 1:
      if diameter_np.shape[0] != n_particles:
        raise ValueError(
          'Expected diameter array length to match the particle count. '
          f'Found diameter.shape={diameter_np.shape} and N={n_particles}.'
        )
      sigma = jnp.asarray(diameter, dtype=dtype)
    else:
      if diameter_np.shape[0] != n_particles:
        raise ValueError(
          'Expected diameter array length to match the particle count. '
          f'Found diameter.shape={diameter_np.shape} and N={n_particles}.'
        )
      sigma = jnp.asarray(diameter[:, 0], dtype=dtype)
    return jnp.reshape(sigma, (n_particles,))

  def _mobility_pair_scalars(mobility_value, n_particles, dtype):
    """Return per-particle mobility scalars as a vector of shape [N]."""
    mobility_arr = jnp.asarray(mobility_value, dtype=dtype)
    if mobility_arr.ndim == 0:
      mobility_vec = jnp.full((n_particles,), mobility_arr)
    elif mobility_arr.ndim == 1:
      if mobility_arr.shape[0] != n_particles:
        raise ValueError(
          'Expected mobility array length to match the particle count. '
          f'Found mobility.shape={mobility_arr.shape} and N={n_particles}.'
        )
      mobility_vec = mobility_arr
    elif mobility_arr.ndim == 2 and mobility_arr.shape[1] == 1:
      if mobility_arr.shape[0] != n_particles:
        raise ValueError(
          'Expected mobility array length to match the particle count. '
          f'Found mobility.shape={mobility_arr.shape} and N={n_particles}.'
        )
      mobility_vec = jnp.reshape(mobility_arr, (n_particles,))
    else:
      raise ValueError(
        'Expected mobility to be a scalar or an array with shape [N] or [N, 1]. '
        f'Found shape={mobility_arr.shape}.'
      )
    return mobility_vec

  @jit
  def init_fn(key, R, **kwargs):
    R = jnp.asarray(R, dtype=work_dtype)
    _ = _canonicalize_particle_diameter(R.shape[0], R.dtype)
    mu = jnp.asarray(kwargs.get('mobility', mobility), dtype=work_dtype)
    time0 = jnp.array(t0, dtype=work_dtype)
    stress0 = jnp.zeros((R.shape[1], R.shape[1]), dtype=work_dtype)
    collided0 = jnp.zeros((R.shape[0],), dtype=bool)
    reached_max0 = jnp.array(False)
    step0 = jnp.array(0, dtype=jnp.int32)
    state = HardSphereBrownianState(R, mu, key, time0, stress0, collided0, reached_max0, step0, R)
    state = canonicalize_mobility(state)
    return state

  def _pair_indices_and_mask(neighbor, n_particles):
    """Return (i_idx, j_idx, mask) for all candidate collision pairs."""
    def _sort_pairs(i_idx, j_idx, mask):
      sent = jnp.asarray(n_particles, dtype=i_idx.dtype)
      i_safe = jnp.where(mask, i_idx, sent)
      j_safe = jnp.where(mask, j_idx, sent)
      key = i_safe * (n_particles + 1) + j_safe
      order = jnp.argsort(key)
      return i_idx[order], j_idx[order], mask[order]

    if neighbor is None:
      i_idx, j_idx = jnp.triu_indices(n_particles, 1)
      mask = jnp.ones_like(i_idx, dtype=bool)
      return i_idx, j_idx, mask

    idx = neighbor.idx
    if partition.is_sparse(neighbor.format):
      if idx.ndim != 2 or idx.shape[0] != 2:
        raise ValueError(
            "brownian_hard_sphere: sparse neighbor.idx must have shape "
            "[2, max_neighbors].")
      src = idx[0]
      dst = idx[1]
      mask = (src < n_particles) & (dst < n_particles) & (src != dst)
      i_idx = jnp.minimum(src, dst)
      j_idx = jnp.maximum(src, dst)
      i_idx = jnp.where(mask, i_idx, 0)
      j_idx = jnp.where(mask, j_idx, 0)
      i_idx, j_idx, mask = _sort_pairs(i_idx, j_idx, mask)

      # Sparse lists can contain both (i, j) and (j, i). Collision handling
      # is pair-wise (undirected), so drop duplicates after canonicalization.
      sent = jnp.asarray(n_particles, dtype=i_idx.dtype)
      prev_i = jnp.concatenate((jnp.array([sent], dtype=i_idx.dtype), i_idx[:-1]))
      prev_j = jnp.concatenate((jnp.array([sent], dtype=j_idx.dtype), j_idx[:-1]))
      dedup = ~((i_idx == prev_i) & (j_idx == prev_j))
      mask = mask & dedup
      return i_idx, j_idx, mask

    if idx.ndim != 2 or idx.shape[0] != n_particles:
      raise ValueError(
          "brownian_hard_sphere: dense neighbor.idx must have shape "
          "[N, max_occupancy].")
    i_broad = jnp.broadcast_to(jnp.arange(n_particles)[:, None], idx.shape)
    i_idx = i_broad.reshape(-1)
    j_idx = idx.reshape(-1)
    mask = (j_idx < n_particles) & (j_idx > i_idx)
    j_idx = jnp.where(mask, j_idx, 0)
    return _sort_pairs(i_idx, j_idx, mask)

  if event_time_tol is None:
    time_tol = jnp.asarray(1e-9, dtype=work_dtype)
  else:
    time_tol = jnp.asarray(event_time_tol, dtype=work_dtype)
  time_tol = jnp.minimum(time_tol, dt)
  # Used to prevent pathological near-zero event times from stalling the loop.
  NO_EVENT_TIME = jnp.asarray(1e8, dtype=work_dtype)

  def _supports_batched_displacement(dim):
    # Many displacement fns (e.g. space.periodic) accept only vector inputs,
    # while `space.shearing` explicitly supports batched inputs. We detect this
    # once at construction time so collision prediction can use the fast path.
    try:
      dummy = jax.ShapeDtypeStruct((2, dim), work_dtype)
      out = jax.eval_shape(
        lambda a, b: displacement_fn(a, b, t=_c(0.0)), dummy, dummy)
      return out.shape == (2, dim)
    except Exception:
      return False

  _batched_disp_2d = _supports_batched_displacement(2)
  _batched_disp_3d = _supports_batched_displacement(3)

  @jit
  def _apply_fn_impl(state, **kwargs):
    step_kwargs = dict(kwargs)
    _kT = jnp.asarray(step_kwargs.pop('kT', kT), dtype=work_dtype)

    R_start, mu, key, time, _, _, _, prev_step, _ = dataclasses.astuple(state)
    R_start = jnp.asarray(R_start, dtype=work_dtype)
    mu = jnp.asarray(mu, dtype=work_dtype)
    time = jnp.asarray(time, dtype=work_dtype)
    dim = R_start.shape[1]
    N = R_start.shape[0]
    t_zero = _c(0.0)
    rel_eps = _c(64.0) * jnp.finfo(work_dtype).eps

    neighbor = step_kwargs.get('neighbor', None)

    if strain_schedule is not None:
      # Exact bookkeeping: integer flip counts, exact rate, and the strain at
      # the start of the step expressed as its reduced value (m_prev = 0 and
      # gamma_0 = r_k), so the in-step crossing time (1/2 sign - r_k) / gdot
      # is resolved in float32 at any total strain.
      step_k = jnp.asarray(prev_step).astype(jnp.int32)
      m_k, r_k = strain_schedule(step_k)
      m_k1, _ = strain_schedule(step_k + jnp.int32(1))
      zero = _c(0.0)
      g_dot_xy = _c(strain_schedule.strain_rate)
      g_dot_xz = g_dot_yz = zero
      curr_xy = jnp.asarray(r_k, dtype=work_dtype)
      curr_xz = curr_yz = zero
      gamma_xy_0, gamma_xz_0, gamma_yz_0 = curr_xy, zero, zero
      m_prev_xy = m_prev_xz = m_prev_yz = jnp.array(0, dtype=jnp.int32)
      m_xy = (m_k1 - m_k).astype(jnp.int32)
      m_xz = m_yz = jnp.array(0, dtype=jnp.int32)
    else:
      # --- Shear rate (unwrapped, for affine velocity) ---
      gamma_xy_0, gamma_xz_0, gamma_yz_0 = shear_at(time, dim)
      gamma_xy_1, gamma_xz_1, gamma_yz_1 = shear_at(time + dt, dim)
      g_dot_xy = (gamma_xy_1 - gamma_xy_0) / dt
      g_dot_xz = (gamma_xz_1 - gamma_xz_0) / dt
      g_dot_yz = (gamma_yz_1 - gamma_yz_0) / dt

      # --- Reduced shear (for force kernels / consistency with shearing remap) ---
      # We track the integer "winding numbers" (m_xy, etc.) which count how many times
      # the shear strain has wrapped around. This is crucial for Lees-Edwards boundary 
      # conditions to ensure particles wrap correctly across the sheared periodic box.
      if remap:
        curr_xy, curr_xz, curr_yz, m_prev_xy, m_prev_xz, m_prev_yz = _reduce_shear_strain(
            gamma_xy_0, gamma_xz_0, gamma_yz_0, dim)
        _, _, _, m_curr_xy, m_curr_xz, m_curr_yz = _reduce_shear_strain(
            gamma_xy_1, gamma_xz_1, gamma_yz_1, dim)
        m_xy = (m_curr_xy - m_prev_xy).astype(jnp.int32)
        m_xz = (m_curr_xz - m_prev_xz).astype(jnp.int32)
        m_yz = (m_curr_yz - m_prev_yz).astype(jnp.int32)
      else:
        curr_xy, curr_xz, curr_yz = gamma_xy_0, gamma_xz_0, gamma_yz_0
        m_xy = m_xz = m_yz = jnp.array(0, dtype=jnp.int32)

    # Guard against multiple remap crossings in a single step. This is rare and
    # can be avoided by reducing dt (or disabling remap).
    if remap and fractional_coordinates:
      too_many = (jnp.abs(m_xy) > 1) | (jnp.abs(m_xz) > 1) | (jnp.abs(m_yz) > 1)

      def _remap_error(flag):
        if flag:
          raise RuntimeError(
              "brownian_hard_sphere: dt crosses multiple shear remap boundaries; "
              "reduce dt or set remap=False.")

      jax.debug.callback(_remap_error, too_many)

    # Setup kwargs for force/energy at the start of the step.
    force_kwargs = dict(step_kwargs)
    if dim >= 3:
      force_kwargs.update({'gamma_xy': curr_xy, 'gamma_xz': curr_xz, 'gamma_yz': curr_yz})
    else:
      force_kwargs['gamma'] = curr_xy
    force_kwargs['t'] = time
    
    # --- Construct Strating "velocity" from force + noise over dt ---
    F = force_fn(R_start, **force_kwargs)
    mobility_arr = jnp.asarray(mu, dtype=R_start.dtype)
    mobility_pair = _mobility_pair_scalars(mu, N, R_start.dtype)
    sigma = _canonicalize_particle_diameter(N, R_start.dtype)

    key, split = random.split(key)
    xi = random.normal(split, R_start.shape, R_start.dtype)
    dR_noise = jnp.sqrt(_c(2.0) * mobility_arr * _kT * dt) * xi
    # Strating's Algorithm: Interpret the Brownian displacement (drift + diffusion) 
    # as a constant "peculiar velocity" over the timestep dt. This allows treating 
    # the dynamics as ballistic between hard-sphere events.
    v_peculiar = (mobility_arr * F * dt + dR_noise) / dt

    # --- Collisional stress bookkeeping ---
    box_for_volume = step_kwargs.get('box', None)
    if box_for_volume is None and _box_at_time is not None:
      box_for_volume = _box_at_time(t=time)

    compute_stress = box_for_volume is not None
    if compute_stress:
      def _stress_mobility_error(flag):
        if flag:
          raise ValueError(
              "brownian_hard_sphere: manuscript collisional stress requires "
              "a finite scalar mobility > 0. Omit box/box_fn to disable "
              "collisional stress for non-positive mobility."
          )

      debug.callback(
          _stress_mobility_error,
          (~jnp.isfinite(mu)) | (mu <= _c(0.0)),
      )
      box_for_volume = jnp.asarray(box_for_volume, dtype=R_start.dtype)
      volume = quantity.volume(dim, box_for_volume)

    stress_zero = jnp.zeros((dim, dim), dtype=R_start.dtype)
    collided_zero = jnp.zeros((N,), dtype=bool)

    # --- Shear-remap discontinuities (fractional positions only) ---
    if remap and fractional_coordinates:
      # Use a safe epsilon to stop simulation steps before the remap boundary.
      # For float32, we need ~1e-5. For float64, 1e-9 is sufficient.
      # We also cap it at 0.5*dt to prevent swallowing the whole step.
      dt_type = jnp.result_type(dt)
      if dt_type == jnp.float64:
        remap_eps = jnp.array(1e-9, dtype=dt_type)
      else:
        remap_eps = jnp.array(1e-5, dtype=dt_type)
      remap_eps = jnp.minimum(remap_eps, _c(0.5) * dt)

      def _remap_cross_time(g0, gdot, m_prev, m_step):
        # Crossing occurs when floor(g + 0.5) changes, i.e. at half-integers.
        m_step_f = jnp.asarray(m_step, dtype=g0.dtype)
        sign = jnp.sign(m_step_f)
        g_cross = jnp.asarray(m_prev, dtype=g0.dtype) + _c(0.5) * sign
        safe_gdot = jnp.where(jnp.abs(gdot) > _c(0.0), gdot, _c(1.0))
        t_cross = (g_cross - g0) / safe_gdot
        t_cross = jnp.clip(t_cross, _c(0.0), dt)
        return jnp.where(m_step != 0, t_cross, NO_EVENT_TIME)

      t_cross_xy = _remap_cross_time(gamma_xy_0, g_dot_xy, m_prev_xy, m_xy)
      if dim >= 3:
        t_cross_xz = _remap_cross_time(gamma_xz_0, g_dot_xz, m_prev_xz, m_xz)
        t_cross_yz = _remap_cross_time(gamma_yz_0, g_dot_yz, m_prev_yz, m_yz)
      else:
        t_cross_xz = t_cross_yz = NO_EVENT_TIME

      pending_xy = m_xy != 0
      pending_xz = (dim >= 3) & (m_xz != 0)
      pending_yz = (dim >= 3) & (m_yz != 0)
    else:
      remap_eps = _c(0.0)
      t_cross_xy = t_cross_xz = t_cross_yz = NO_EVENT_TIME
      pending_xy = jnp.array(False)
      pending_xz = jnp.array(False)
      pending_yz = jnp.array(False)

    # --- Event-driven collision loop ---
    use_batched_disp = _batched_disp_3d if dim >= 3 else _batched_disp_2d

    # Helper: build kwargs with explicit reduced gamma at a given sub-step time.
    # This avoids the float32 precision bug where shear_rate * (large_time + offset)
    # loses precision at large times, causing floor(gamma + 0.5) to land on the
    # wrong side of a half-integer remap boundary.  By computing gamma from the
    # start-of-step REDUCED value (magnitude < 1) + a small linear increment,
    # float32 has ample precision to resolve the remap crossing.
    def _make_gamma_kwargs(t_rel):
      """Return kwargs dict with explicit gamma at sub-step time t_rel."""
      kw = dict(step_kwargs)
      kw.pop('gamma', None)
      kw.pop('gamma_xy', None)
      kw.pop('gamma_xz', None)
      kw.pop('gamma_yz', None)
      kw.pop('t', None)
      g_xy = curr_xy + g_dot_xy * t_rel
      if dim >= 3:
        g_xz = curr_xz + g_dot_xz * t_rel
        g_yz = curr_yz + g_dot_yz * t_rel
        kw['gamma_xy'] = g_xy
        kw['gamma_xz'] = g_xz
        kw['gamma_yz'] = g_yz
      else:
        kw['gamma'] = g_xy
      return kw

    def _disp_at(Ra, Rb, t_rel):
      """Displacement using explicit gamma at sub-step time."""
      kw = _make_gamma_kwargs(t_rel)
      if use_batched_disp:
        return displacement_fn(Ra, Rb, **kw)
      else:
        return jax.vmap(lambda a, b: displacement_fn(a, b, **kw))(Ra, Rb)

    def _disp_single_at(Ra, Rb, t_rel):
      """Single-pair displacement using explicit gamma."""
      kw = _make_gamma_kwargs(t_rel)
      return displacement_fn(Ra, Rb, **kw)

    def _advance_no_collision(loop_init):
      def loop_cond(loop_state):
        t_curr, _, _, _, _, count, *_ = loop_state
        return (t_curr < dt - time_tol) & (count < max_collision_loops)

      def loop_body(loop_state):
        t_curr, R_curr, V_curr, stress_accum, collided_accum, count, pend_xy, pend_xz, pend_yz = loop_state

        pend_any = pend_xy | pend_xz | pend_yz
        t_next_remap = jnp.minimum(
            jnp.minimum(
                jnp.where(pend_xy, t_cross_xy, NO_EVENT_TIME),
                jnp.where(pend_xz, t_cross_xz, NO_EVENT_TIME),
            ),
            jnp.where(pend_yz, t_cross_yz, NO_EVENT_TIME),
        )

        do_remap_now = pend_any & (t_curr >= t_next_remap - remap_eps)

        def _apply_remap_event(_):
          apply_xy = pend_xy & (jnp.abs(t_cross_xy - t_next_remap) <= remap_eps)
          apply_xz = pend_xz & (jnp.abs(t_cross_xz - t_next_remap) <= remap_eps)
          apply_yz = pend_yz & (jnp.abs(t_cross_yz - t_next_remap) <= remap_eps)

          m_apply_xy = jnp.where(apply_xy, m_xy, jnp.array(0, dtype=jnp.int32))
          m_apply_xz = jnp.where(apply_xz, m_xz, jnp.array(0, dtype=jnp.int32))
          m_apply_yz = jnp.where(apply_yz, m_yz, jnp.array(0, dtype=jnp.int32))

          # Apply the coordinate discontinuity. This keeps particles inside the 
          # fundamental simulation box by wrapping them when the box shears too far.
          R_remap = _apply_fractional_shear_remap(R_curr, m_apply_xy, m_apply_xz, m_apply_yz, dim)
          t_new = jnp.minimum(t_next_remap + remap_eps, dt)

          return (
              t_new,
              R_remap,
              V_curr,
              stress_accum,
              collided_accum,
              count + 1,
              pend_xy & (~apply_xy),
              pend_xz & (~apply_xz),
              pend_yz & (~apply_yz),
          )

        def _advance_linear(_):
          step_limit_remap = jnp.where(pend_any, t_next_remap - remap_eps, dt)
          step = jnp.minimum(dt - t_curr, step_limit_remap - t_curr)
          step = jnp.maximum(step, _c(0.0))

          dR_step = V_curr * step
          if not fractional_coordinates:
            dR_step = dR_step + _affine_velocity(R_curr, g_dot_xy, g_dot_xz, g_dot_yz) * step

          kw_shift = _make_gamma_kwargs(t_curr + step)
          R_next = shift_fn(R_curr, dR_step, **kw_shift)

          return (
              t_curr + step,
              R_next,
              V_curr,
              stress_accum,
              collided_accum,
              count + 1,
              pend_xy,
              pend_xz,
              pend_yz,
          )

        return lax.cond(do_remap_now, _apply_remap_event, _advance_linear, operand=None)

      return lax.while_loop(loop_cond, loop_body, loop_init)

    # Global pair-time recomputation for all neighbor list formats.
    i_idx, j_idx, pair_mask = _pair_indices_and_mask(neighbor, N)
    sigma_ij = 0.5 * (sigma[i_idx] + sigma[j_idx])
    sigma_ij_sq = sigma_ij ** 2

    def _pair_geom_tol(sigma_pair):
      # Geometric contact tolerance in distance units.
      return jnp.maximum(
          rel_eps * jnp.maximum(sigma_pair, _c(1.0)),
          _c(2.0) * time_tol)

    if i_idx.size == 0:
      loop_init = (
          t_zero,
          R_start,
          v_peculiar,
          stress_zero,
          collided_zero,
          0,
          pending_xy,
          pending_xz,
          pending_yz,
      )
      (
          t_final,
          R_final,
          _,
          stress_accum,
          collided_accum,
          loop_count,
          pend_xy_f,
          pend_xz_f,
          pend_yz_f,
      ) = _advance_no_collision(loop_init)
    else:
      loop_init = (
          t_zero,
          R_start,
          v_peculiar,
          stress_zero,
          collided_zero,
          0,
          pending_xy,
          pending_xz,
          pending_yz,
      )

      def loop_cond(loop_state):
        t_curr, _, _, _, _, count, pend_xy, pend_xz, pend_yz = loop_state
        needs_work = (t_curr < dt - time_tol) | pend_xy | pend_xz | pend_yz
        return needs_work & (count < max_collision_loops)

      def loop_body(loop_state):
        (t_curr,
         R_curr,
         V_curr,
         stress_accum,
         collided_accum,
         count,
         pend_xy,
         pend_xz,
         pend_yz) = loop_state

        pend_any = pend_xy | pend_xz | pend_yz
        t_next_remap = jnp.minimum(
            jnp.minimum(
                jnp.where(pend_xy, t_cross_xy, NO_EVENT_TIME),
                jnp.where(pend_xz, t_cross_xz, NO_EVENT_TIME),
            ),
            jnp.where(pend_yz, t_cross_yz, NO_EVENT_TIME),
        )

        do_remap_now = pend_any & (t_curr >= t_next_remap - remap_eps)

        def _apply_remap_event(_):
          apply_xy = pend_xy & (jnp.abs(t_cross_xy - t_next_remap) <= remap_eps)
          apply_xz = pend_xz & (jnp.abs(t_cross_xz - t_next_remap) <= remap_eps)
          apply_yz = pend_yz & (jnp.abs(t_cross_yz - t_next_remap) <= remap_eps)

          m_apply_xy = jnp.where(apply_xy, m_xy, jnp.array(0, dtype=jnp.int32))
          m_apply_xz = jnp.where(apply_xz, m_xz, jnp.array(0, dtype=jnp.int32))
          m_apply_yz = jnp.where(apply_yz, m_yz, jnp.array(0, dtype=jnp.int32))

          R_remap = _apply_fractional_shear_remap(R_curr, m_apply_xy, m_apply_xz, m_apply_yz, dim)

          t_new = jnp.minimum(t_next_remap + remap_eps, dt)

          return (
              t_new,
              R_remap,
              V_curr,
              stress_accum,
              collided_accum,
              count,
              pend_xy & (~apply_xy),
              pend_xz & (~apply_xz),
              pend_yz & (~apply_yz),
          )

        def _advance_to_next_event(_):
          dt_rem = dt - t_curr

          Ri = R_curr[i_idx]
          Rj = R_curr[j_idx]
          Vi = V_curr[i_idx]
          Vj = V_curr[j_idx]

          # Use explicit gamma (from start-of-step reduced value + linear
          # increment) instead of t to avoid float32 precision loss at large
          # simulation times.  See _make_gamma_kwargs / _disp_at.
          dr = _disp_at(Ri, Rj, t_curr)

          # Relative velocity includes both the peculiar velocity difference and the 
          # affine shear flow difference. Note: This assumes linear affine motion 
          # during the sub-step (O(t^2) shear advection of Brownian motion is ignored).
          dv = (Vi - Vj) + _affine_relative_velocity(dr, g_dot_xy, g_dot_xz, g_dot_yz)

          dist_sq = jnp.sum(dr * dr, axis=-1)
          a = jnp.sum(dv * dv, axis=-1)
          b = _c(2.0) * jnp.sum(dr * dv, axis=-1)
          c = dist_sq - sigma_ij_sq
          dist = jnp.sqrt(jnp.maximum(dist_sq, _c(0.0)))
          overlap_tol = _pair_geom_tol(sigma_ij)
          overlap_tol_sq = jnp.maximum(
              _c(2.0) * sigma_ij * overlap_tol, overlap_tol * overlap_tol)
          delta_raw = b**2 - _c(2.0) * _c(2.0) * a * c

          is_overlapping = c < -overlap_tol_sq
          is_near_contact = dist <= (sigma_ij + overlap_tol)
          is_approaching = b < 0
          a_tol = jnp.maximum(_c(1e-12), rel_eps)
          valid_quad = a > a_tol

          delta = jnp.maximum(delta_raw, _c(0.0))
          safe_a = jnp.where(valid_quad, a, _c(1.0))
          t_hit = (-b - jnp.sqrt(delta)) / (_c(2.0) * safe_a)
          t_hit = jnp.where(valid_quad, t_hit, NO_EVENT_TIME)
          t_hit = jnp.where(
            is_approaching & (t_hit >= _c(0.0)) & (delta_raw >= -overlap_tol_sq),
            t_hit,
            NO_EVENT_TIME,
          )

          resolve_now = is_overlapping | (is_approaching & (is_near_contact | (t_hit <= time_tol)))
          t_event = jnp.where(resolve_now, _c(0.0), t_hit)
          times = jnp.where(t_event >= _c(0.0), t_event, NO_EVENT_TIME)
          times = jnp.where(pair_mask, times, NO_EVENT_TIME)

          min_t_rel = jnp.min(times)
          coll_idx = jnp.argmin(times)

          step_limit_remap = jnp.where(
            pend_any, jnp.maximum((t_next_remap - remap_eps) - t_curr, _c(0.0)), dt_rem)
          step = jnp.minimum(min_t_rel, jnp.minimum(dt_rem, step_limit_remap))
          step = jnp.maximum(step, _c(0.0))

          dR_step = V_curr * step
          if not fractional_coordinates:
            dR_step = dR_step + _affine_velocity(R_curr, g_dot_xy, g_dot_xz, g_dot_yz) * step

          kw_shift = _make_gamma_kwargs(t_curr + step)
          R_next = shift_fn(R_curr, dR_step, **kw_shift)
          t_next = t_curr + step

          is_coll = (
            (min_t_rel <= dt_rem + time_tol)
            & (min_t_rel <= step + time_tol)
            & (min_t_rel < NO_EVENT_TIME)
          )

          def _apply_collision_reflection(v_arr):
            idx_dtype = i_idx.dtype
            ii = i_idx[coll_idx].astype(idx_dtype)
            jj = j_idx[coll_idx].astype(idx_dtype)
            p_i = R_next[ii]
            p_j = R_next[jj]
            v_i = v_arr[ii]
            v_j = v_arr[jj]

            dr = _disp_single_at(p_i, p_j, t_curr + step)
            dist = space.distance(dr)
            n = dr / (dist + jnp.maximum(_c(1e-12), rel_eps))
            sigma_pair = sigma_ij[coll_idx]
            mu_i = mobility_pair[ii]
            mu_j = mobility_pair[jj]
            mu_sum = mu_i + mu_j

            dv_aff = _affine_relative_velocity(dr, g_dot_xy, g_dot_xz, g_dot_yz)
            g_n = jnp.dot((v_i - v_j) + dv_aff, n)
            alpha_i = jnp.where(
                mu_sum > _c(0.0), _c(2.0) * mu_i / mu_sum, _c(1.0))
            alpha_j = jnp.where(
                mu_sum > _c(0.0), _c(2.0) * mu_j / mu_sum, _c(1.0))
            normal_kick_i = jnp.where(g_n < _c(0.0), alpha_i * g_n, _c(0.0))
            normal_kick_j = jnp.where(g_n < _c(0.0), alpha_j * g_n, _c(0.0))

            v_i_new = v_i - normal_kick_i * n
            v_j_new = v_j + normal_kick_j * n
            # Update the peculiar velocities with the collision impulse.
            # The affine part of the velocity is unchanged by the collision itself.
            v_next = v_arr.at[ii].set(v_i_new).at[jj].set(v_j_new)

            overlap = sigma_pair - dist

            def _correct_positions(Rin):
              w_i = jnp.where(mu_sum > _c(0.0), mu_i / mu_sum, _c(0.5))
              w_j = jnp.where(mu_sum > _c(0.0), mu_j / mu_sum, _c(0.5))
              Ri_new = shift_fn(Rin[ii], w_i * overlap * n, **kw_shift)
              Rj_new = shift_fn(Rin[jj], -w_j * overlap * n, **kw_shift)
              return Rin.at[ii].set(Ri_new).at[jj].set(Rj_new)

            if compute_stress:
              # TODO: Generalize the manuscript stress estimator to
              # per-particle mobility arrays. For now collisional stress is
              # restricted to scalar positive mobility and uses the event-local
              # displacement correction ΔX_event = Δv_i * (dt - t_event).
              dv_i = v_i_new - v_i
              r_contact = sigma_pair * n
              remaining_time = jnp.maximum(dt - (t_curr + step), _c(0.0))
              delta_x_event = dv_i * remaining_time
              delta_j_event = delta_x_event / mu
              stress_inc = _hard_sphere_collisional_stress_dyad(
                  r_contact, delta_j_event)
            else:
              stress_inc = stress_zero

            R_corr = lax.cond(
                overlap > _c(0.0), _correct_positions, lambda Rin: Rin, R_next)
            return v_next, R_corr, stress_inc, ii, jj

          zero_idx = jnp.array(0, dtype=i_idx.dtype)
          V_next, R_step_next, stress_inc, ii, jj = lax.cond(
              is_coll,
              _apply_collision_reflection,
              lambda v_arr: (v_arr, R_next, stress_zero, zero_idx, zero_idx),
              V_curr,
          )

          collided_next = lax.cond(
              is_coll,
              lambda c: c.at[ii].set(True).at[jj].set(True),
              lambda c: c,
              collided_accum,
          )

          return (
              t_next,
              R_step_next,
              V_next,
              stress_accum + stress_inc,
              collided_next,
              count + 1,
              pend_xy,
              pend_xz,
              pend_yz,
          )

        return lax.cond(do_remap_now, _apply_remap_event, _advance_to_next_event, operand=None)

      (
          t_final,
          R_final,
          _,
          stress_accum,
          collided_accum,
          loop_count,
          pend_xy_f,
          pend_xz_f,
          pend_yz_f,
      ) = lax.while_loop(loop_cond, loop_body, loop_init)

    def _collision_loop_error(reached_limit):
      if reached_limit:
        raise RuntimeError(
            "Hard sphere BD: exceeded max_collision_loops="
            f"{max_collision_loops} within one dt.")

    needs_work_final = (
      (t_final < dt - time_tol) | pend_xy_f | pend_xz_f | pend_yz_f)
    is_unfinished = needs_work_final & (loop_count >= max_collision_loops)
    # Safety check: raise a Python error if the collision loop exceeds the
    # max per-step limit. This uses a host callback (requires a CPU backend)
    # and can slow GPU runs. Uncomment to enable strict checking.
    # jax.debug.callback(_collision_loop_error, is_unfinished)

    # Safety: apply any pending remaps if we exited early.
    if remap and fractional_coordinates:
      pend_any_f = pend_xy_f | pend_xz_f | pend_yz_f

      def _apply_remaining(Rin):
        m_xy_rem = jnp.where(pend_xy_f, m_xy, jnp.array(0, dtype=jnp.int32))
        m_xz_rem = jnp.where(pend_xz_f, m_xz, jnp.array(0, dtype=jnp.int32))
        m_yz_rem = jnp.where(pend_yz_f, m_yz, jnp.array(0, dtype=jnp.int32))
        return _apply_fractional_shear_remap(Rin, m_xy_rem, m_xz_rem, m_yz_rem, dim)

      R_final = lax.cond(pend_any_f, _apply_remaining, lambda Rin: Rin, R_final)

    # Convention: return the Cauchy stress (negative of the momentum flux /
    # pressure tensor), matching common rheology/Irving-Kirkwood conventions.
    stress = -stress_accum / (volume * dt) if compute_stress else stress_zero
    
    next_step = prev_step + jnp.int32(1)
    return HardSphereBrownianState(R_final, mu, key, time + dt, stress, collided_accum, is_unfinished, next_step, R_final)

  def apply_fn(state, **kwargs):
    box_for_volume = kwargs.get('box', None)
    if box_for_volume is None and _box_at_time is not None:
      box_for_volume = _box_at_time(t=state.time)

    if box_for_volume is not None:
      mobility_value = state.mobility
      mobility_ndim = getattr(mobility_value, 'ndim', np.ndim(mobility_value))
      if mobility_ndim != 0:
        raise ValueError(
          'brownian_hard_sphere: manuscript collisional stress requires '
          'a scalar positive mobility. Omit box/box_fn to disable '
          'collisional stress for array-valued mobility.'
        )
      if not isinstance(mobility_value, jax.core.Tracer):
        mu_np = np.asarray(mobility_value)
        mu_scalar = float(mu_np)
        if (not np.isfinite(mu_scalar)) or mu_scalar <= 0.0:
          raise ValueError(
            'brownian_hard_sphere: manuscript collisional stress requires '
            'a finite scalar mobility > 0. Omit box/box_fn to disable '
            'collisional stress for non-positive mobility.'
          )

    return _apply_fn_impl(state, **kwargs)

  return init_fn, apply_fn
