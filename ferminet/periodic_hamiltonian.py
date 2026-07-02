"""Local energy for periodic (lattice/solid-state) systems.

Drop-in replacement for ferminet.hamiltonian.local_energy: same kinetic
energy machinery (unchanged -- the kinetic energy only depends on the
wavefunction f, not on whether the system is periodic), but the potential
energy is computed via Ewald summation over the unit cell instead of the
isolated-cluster Coulomb sum in hamiltonian.potential_energy.

Wire this in via the existing FermiNet config hooks (no changes to train.py
needed):

    cfg.system.lattice_vectors = np.array([[a, 0, 0], [0, a, 0], [0, 0, a]])
    cfg.system.make_local_energy_fn = 'ferminet.periodic_hamiltonian.make_local_energy'
    cfg.system.make_local_energy_kwargs = {'lattice_vectors': cfg.system.lattice_vectors}
"""

from typing import Optional, Sequence, Tuple

import chex
from ferminet import hamiltonian
from ferminet import networks
import jax.numpy as jnp
import numpy as np

import ewald  # the module created alongside this file


def make_local_energy(
    f: networks.FermiNetLike,
    charges: jnp.ndarray,
    nspins: Sequence[int],
    lattice_vectors: np.ndarray,
    use_scan: bool = False,
    complex_output: bool = False,
    laplacian_method: str = 'default',
    ewald_alpha: Optional[float] = None,
    ewald_tol: float = 1e-10,
    **unused_kwargs,
) -> hamiltonian.LocalEnergy:
  """Builds the periodic local energy function (matches MakeLocalEnergy).

  Args:
    f: wavefunction, signature f(params, pos, spins, atoms, charges) ->
      (sign, log|psi|), exactly as for the non-periodic case.
    charges: (natoms,) nuclear charges of the atoms in the home unit cell.
    nspins: number of spin-up, spin-down electrons.
    lattice_vectors: (ndim, ndim) array of real-space lattice vectors (rows),
      in Bohr. This is the only new physical input needed for a periodic
      calculation -- no extra atoms are added.
    use_scan: passed through to the kinetic energy (see hamiltonian.py).
    complex_output: whether f returns a complex-valued wavefunction.
    laplacian_method: 'default' or 'folx'; see hamiltonian.py.
    ewald_alpha: Ewald splitting parameter; auto-chosen from the cell volume
      if None (see ewald.make_ewald_params).
    ewald_tol: target truncation error for the Ewald real/reciprocal sums.
    **unused_kwargs: excited-state/pseudopotential kwargs from the base
      config that are not yet supported for periodic systems are accepted
      and ignored here, so this function is a safe drop-in for
      cfg.system.make_local_energy_kwargs without needing to prune the dict.

  Returns:
    Callable e_l(params, key, data) -> (energy, None), matching
    hamiltonian.LocalEnergy.
  """
  del nspins  # unused, as in hamiltonian.local_energy

  ewald_params = ewald.make_ewald_params(
      lattice_vectors, alpha=ewald_alpha, tol=ewald_tol)

  kinetic_energy_fn = hamiltonian.local_kinetic_energy(
      f,
      use_scan=use_scan,
      complex_output=complex_output,
      laplacian_method=laplacian_method,
  )

  def _periodic_potential_energy(positions: jnp.ndarray,
                                  atoms: jnp.ndarray) -> jnp.ndarray:
    """Ewald-summed electron-electron + electron-nuclear + nuclear-nuclear."""
    nelec = positions.shape[0] // atoms.shape[1]
    electron_pos = jnp.reshape(positions, [nelec, atoms.shape[1]])
    all_pos = jnp.concatenate([electron_pos, atoms], axis=0)
    all_charges = jnp.concatenate(
        [-jnp.ones(nelec, dtype=charges.dtype), charges], axis=0)
    return ewald.ewald_energy(all_pos, all_charges, ewald_params)

  def _e_l(
      params: networks.ParamTree,
      key: chex.PRNGKey,
      data: networks.FermiNetData,
  ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    del key  # unused (no pseudopotential quadrature for periodic systems yet)
    potential = _periodic_potential_energy(data.positions, data.atoms)
    kinetic = kinetic_energy_fn(params, data)
    return potential + kinetic, None

  return _e_l
