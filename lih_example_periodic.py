import sys
import numpy as np
from absl import logging
from ferminet.utils import system
from ferminet import base_config
from ferminet import train

logging.get_absl_handler().python_handler.stream = sys.stdout
logging.set_verbosity(logging.INFO)

a = 7.72

# Lattice vectors (cubic), in Bohr.
lattice_vectors = np.array([
    [a, 0, 0],
    [0, a, 0],
    [0, 0, a],
])

# Basis atoms specified as FRACTIONAL coordinates of the unit cell, then
# converted to Cartesian Bohr -- this is the actual unit-cell specification;
# nothing beyond these two atoms is ever instantiated. Periodicity is
# handled entirely by the Ewald potential (see periodic_hamiltonian.py),
# not by listing extra atoms.
fractional_coords = np.array([
    [0.0, 0.0, 0.0],  # Li at the origin of every cell
    [0.5, 0.5, 0.5],  # H at the center of every cell
])
cartesian_coords = fractional_coords @ lattice_vectors

cfg = base_config.default()

cfg.system.molecule = [
    system.Atom('Li', tuple(cartesian_coords[0])),
    system.Atom('H', tuple(cartesian_coords[1])),
]
cfg.system.electrons = (2, 2)

cfg.network.network_type = 'psiformer'

# --- Periodic potential energy hookup ---
# This is the one new piece: route the local energy calculation through
# Ewald summation instead of the isolated-cluster Coulomb sum, using the
# unit cell defined above. No atoms beyond the unit cell are ever created.
cfg.system.lattice_vectors = lattice_vectors
cfg.system.make_local_energy_fn = 'periodic_hamiltonian.make_local_energy'
cfg.system.make_local_energy_kwargs = {
    'lattice_vectors': lattice_vectors,
}

# Training Hyperparameters
cfg.batch_size = 256
cfg.pretrain.iterations = 500
cfg.optim.iterations = 500

# Checkpoints
cfg.log.save_frequency = 500
cfg.log.save_checkpoints = True
cfg.log.restore_path = None

print(cfg.system.electrons)
print(type(cfg.system.electrons))

# NOTE: train.train() does not take a `lattice` argument -- periodicity is
# fully determined by cfg.system.make_local_energy_fn/kwargs above.
train.train(cfg)

# Plotting
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

logs_dir = Path("logs")
latest_run = max(
    (d for d in logs_dir.iterdir() if d.is_dir() and d.name.startswith("ferminet_")),
    key=lambda d: d.stat().st_mtime,
)

csv_path = latest_run / "train_stats.csv"
df = pd.read_csv(csv_path)

final_energy = df['energy'].iloc[-1]
print(f"Final Periodic Ground-State Energy: {final_energy:.5f} Ha")

plt.figure(figsize=(10, 5))
plt.plot(df['step'], df['energy'], label=f'{cfg.network.network_type.capitalize()} LiH (periodic)', color='#00CC99')
plt.xlabel('Training Step')
plt.ylabel('Energy (Hartrees)')
plt.title('Periodic LiH Energy Optimization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lih_convergence_curve.png', dpi=300)
print("Convergence plot saved as 'lih_convergence_curve.png'!")
