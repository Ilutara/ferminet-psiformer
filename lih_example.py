import sys
import numpy as np
from absl import logging
from ferminet.utils import system
from ferminet import base_config
from ferminet import train

logging.get_absl_handler().python_handler.stream = sys.stdout
logging.set_verbosity(logging.INFO)

a = 7.72

cfg = base_config.default()

# Lattice vectors (cubic)
cfg.system.lattice_vectors = np.array([
    [a,   0,   0],
    [0,   a,   0],
    [0,   0,   a],
])

cfg.system.atoms = ['Li', 'H']
cfg.system.fractional_coords = np.array([
    [0.0, 0.0, 0.0],  # Li at the origin of every cell
    [0.5, 0.5, 0.5],  # H at the center of every cell
])
# Basis atoms at fractional coords (0,0,0) and (0.5,0.5,0.5)
# converted to Cartesian Bohr which defines the periodically repeated unit cell
cfg.system.molecule = [
    system.Atom('Li', (0., 0., 0.)),
    system.Atom('H', (0.5, 0.5, 0.5)),
]

cfg.system.electrons = (2, 2)

cfg.network.network_type = 'psiformer'

# Training Hyperparameters
cfg.batch_size = 256  # Reduced batch size due to massive memory footprint of 142 electrons
cfg.pretrain.iterations = 500
cfg.optim.iterations = 500

# Checkpoints
cfg.log.save_frequency = 500
cfg.log.save_checkpoints = True
cfg.log.restore_path = None

#cfg.pretrain.basis = 'lanl2dz'
#cfg.pretrain.ecp = 'lanl2dz'

# Run training
print(cfg.system.electrons)
print(type(cfg.system.electrons))
train.train(cfg, lattice=True) #--!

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
plt.plot(df['step'], df['energy'], label=f'{cfg.network.network_type.capitalize()} LiH', color='#00CC99')
plt.xlabel('Training Step')
plt.ylabel('Energy (Hartrees)')
plt.title(f'Periodic LiH Energy Optimization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lih_convergence_curve.png', dpi=300)
print("Convergence plot saved as 'lih_convergence_curve.png'!")
