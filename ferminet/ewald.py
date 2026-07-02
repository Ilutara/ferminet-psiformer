"""Ewald summation for the periodic Coulomb energy of point charges.

Given a unit cell (lattice vectors) and the positions/charges of all
particles inside it (electrons treated as charge -1, nuclei as their atomic
number), this computes the *exact* electrostatic energy of the infinite
periodic array of images, without ever materializing extra atoms or
electrons. This replaces hamiltonian.potential_energy (which assumes an
isolated, non-periodic system) for lattice/solid-state calculations.

Standard reference: Ewald (1921); see e.g. Allen & Tildesley, "Computer
Simulation of Liquids", App. F, for the formulas used here.
"""

import dataclasses
import itertools
from typing import Optional

import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class EwaldParams:
  """Precomputed, static (non-traced) Ewald summation constants.

  These depend only on the lattice geometry, not on electron positions, so
  they are computed once in plain numpy when the local energy function is
  built and then closed over as constants inside the jitted/traced energy
  function.

  Attributes:
    alpha: Ewald splitting parameter (inverse length).
    volume: Unit cell volume.
    real_vectors: Real-space lattice translation vectors to sum over,
      including the zero vector. Shape (n_real, ndim).
    recip_vectors: Reciprocal-space vectors to sum over, EXCLUDING k=0.
      Shape (n_recip, ndim).
  """
  alpha: float
  volume: float
  real_vectors: jnp.ndarray
  recip_vectors: jnp.ndarray


def _lattice_points(basis: np.ndarray, cutoff: float,
                     include_zero: bool) -> np.ndarray:
  """Enumerates integer combinations of `basis` vectors within `cutoff`.

  Args:
    basis: (ndim, ndim) array whose rows are the basis vectors (real-space
      lattice vectors or reciprocal lattice vectors).
    cutoff: maximum Euclidean norm of returned vectors.
    include_zero: whether to include the zero vector in the output.

  Returns:
    Array of shape (n, ndim) of basis-vector integer combinations with norm
    <= cutoff.
  """
  # Bound how many integer multiples of each basis vector could possibly be
  # needed to reach `cutoff`, using the basis vector norms as a (loose but
  # safe) bound.
  basis_norms = np.linalg.norm(basis, axis=1)
  max_n = np.maximum(1, np.ceil(cutoff / basis_norms).astype(int))

  ranges = [range(-m, m + 1) for m in max_n]
  points = []
  for combo in itertools.product(*ranges):
    if not include_zero and all(c == 0 for c in combo):
      continue
    vec = np.asarray(combo) @ basis
    if np.linalg.norm(vec) <= cutoff:
      points.append(vec)
  if not points:
    points = [np.zeros(basis.shape[1])] if include_zero else []
  return np.asarray(points, dtype=np.float64)


def make_ewald_params(
    lattice_vectors: np.ndarray,
    alpha: Optional[float] = None,
    tol: float = 1e-10,
) -> EwaldParams:
  """Builds the static geometry needed for Ewald summation in a given cell.

  Args:
    lattice_vectors: (ndim, ndim) array; row i is the i-th real-space lattice
      vector, in Bohr (atomic units), matching the convention used for atom
      positions elsewhere in FermiNet.
    alpha: Ewald splitting parameter. If None, a sensible default is chosen
      from the cell volume (Fincham-style heuristic), trading off real- vs
      reciprocal-space cost.
    tol: target truncation error used to set the real- and reciprocal-space
      cutoff radii given `alpha`. Smaller tol -> more image/k-vectors -> more
      accurate but slower.

  Returns:
    EwaldParams with alpha, volume, and the lists of real/reciprocal vectors
    to sum over.
  """
  lattice_vectors = np.asarray(lattice_vectors, dtype=np.float64)
  ndim = lattice_vectors.shape[0]
  volume = np.abs(np.linalg.det(lattice_vectors))
  recip_basis = 2 * np.pi * np.linalg.inv(lattice_vectors).T

  if alpha is None:
    # Heuristic: balances real- and reciprocal-space vector counts for a
    # roughly cubic cell of this volume. Works well in practice for
    # tol ~ 1e-8-1e-10; tighten/loosen via the `tol` and `alpha` args if a
    # particular cell needs it.
    alpha = float(np.sqrt(np.pi) * (volume ** (-1.0 / ndim)))

  # Standard Ewald error bounds: erfc(alpha * r_cut) ~ tol and
  # exp(-k_cut^2 / (4 alpha^2)) ~ tol.
  log_tol = -np.log(tol)
  r_cut = np.sqrt(log_tol) / alpha
  k_cut = 2 * alpha * np.sqrt(log_tol)

  real_vectors = _lattice_points(lattice_vectors, r_cut, include_zero=True)
  recip_vectors = _lattice_points(recip_basis, k_cut, include_zero=False)

  return EwaldParams(
      alpha=alpha,
      volume=float(volume),
      real_vectors=jnp.asarray(real_vectors),
      recip_vectors=jnp.asarray(recip_vectors),
  )


def ewald_energy(
    positions: jnp.ndarray,
    charges: jnp.ndarray,
    ewald_params: EwaldParams,
) -> jnp.ndarray:
  """Total periodic Coulomb energy of a set of point charges in a unit cell.

  This single sum implicitly contains electron-electron, electron-nuclear,
  AND nuclear-nuclear contributions if `positions`/`charges` contains both
  electrons (charge -1) and nuclei (charge = atomic number) -- it replaces
  hamiltonian.potential_energy for periodic systems. Interactions with all
  periodic images are included via Ewald summation; no extra particles are
  ever instantiated.

  Args:
    positions: (n, ndim) Cartesian positions of all charges in the home
      cell.
    charges: (n,) charge of each particle (e.g. -1 for electrons, Z for
      nuclei).
    ewald_params: precomputed lattice geometry from `make_ewald_params`.

  Returns:
    Scalar total electrostatic energy (Hartree, atomic units), equal to the
    energy of the infinite periodic array of images of this configuration.
  """
  alpha = ewald_params.alpha
  volume = ewald_params.volume
  real_vectors = ewald_params.real_vectors
  recip_vectors = ewald_params.recip_vectors

  qq = charges[:, None] * charges[None, :]  # (n, n)

  # --- Real-space sum ---
  # diff[i, j] = r_i - r_j; for each image vector n we look at r_i - r_j + n.
  diff = positions[:, None, :] - positions[None, :, :]  # (n, n, ndim)
  shifted = diff[None, :, :, :] + real_vectors[:, None, None, :]
  r = jnp.linalg.norm(shifted, axis=-1)  # (n_real, n, n)

  # The only true singularity is i == j at the zero image vector; mask it
  # out (it is a structural, not data-dependent, zero).
  n = positions.shape[0]
  eye = jnp.eye(n)
  is_zero_image = jnp.all(real_vectors == 0, axis=-1)  # (n_real,)
  self_mask = is_zero_image[:, None, None] * eye[None, :, :]
  r_safe = jnp.where(self_mask > 0, 1.0, r)  # avoid 0/0 under grad

  real_terms = jax_erfc(alpha * r_safe) / r_safe
  real_terms = jnp.where(self_mask > 0, 0.0, real_terms)
  e_real = 0.5 * jnp.sum(qq[None, :, :] * real_terms)

  # --- Reciprocal-space sum ---
  k2 = jnp.sum(recip_vectors ** 2, axis=-1)  # (n_recip,)
  kr = recip_vectors @ positions.T  # (n_recip, n)
  structure_factor = jnp.sum(
      charges[None, :] * jnp.exp(1j * kr), axis=-1)  # (n_recip,)
  s2 = jnp.abs(structure_factor) ** 2
  e_recip = (1.0 / (2.0 * volume)) * jnp.sum(
      (4.0 * jnp.pi / k2) * jnp.exp(-k2 / (4.0 * alpha ** 2)) * s2)

  # --- Self-energy correction ---
  e_self = -(alpha / jnp.sqrt(jnp.pi)) * jnp.sum(charges ** 2)

  # --- Neutralizing background (only nonzero for a non-neutral cell) ---
  e_background = -(jnp.pi / (2.0 * volume * alpha ** 2)) * jnp.sum(
      charges) ** 2

  return e_real + e_recip + e_self + e_background


def jax_erfc(x: jnp.ndarray) -> jnp.ndarray:
  """Thin wrapper so this module only depends on jax.numpy at the top."""
  from jax.scipy.special import erfc  # pylint: disable=g-import-not-at-top
  return erfc(x)
