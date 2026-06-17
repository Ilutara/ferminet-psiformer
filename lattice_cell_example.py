import sys

from absl import logging
from ferminet.utils import system
from ferminet import base_config
from ferminet import train

# Optional, for also printing training progress to STDOUT.
# If running a script, you can also just use the --alsologtostderr flag.
logging.get_absl_handler().python_handler.stream = sys.stdout
logging.set_verbosity(logging.INFO)

# Define H2 molecule
cfg = base_config.default()
cfg.system.electrons = (1,1)  # (alpha electrons, beta electrons)
cfg.system.molecule = [system.Atom('H', (0, 0, -1)), system.Atom('H', (0, 0, 1))]

# Model (Ferminet or Psiformer)
#cfg.network.network_type = 'psiformer'

# Set training parameters
cfg.batch_size = 256
cfg.pretrain.iterations = 2000 #default: 1000
cfg.optim.iterations = 6000 #default: 1000000

# Checkpoints
cfg.log.save_frequency = 2000
cfg.log.save_checkpoints = True

train.train(cfg) #---!

#----------------------------------
#do stuff
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('train_stats.csv')
final_energy = df['energy'].iloc[-1]
final_mean = df['ewmean'].iloc[-1]
final_variance = df['ewvar'].iloc[-1]

print(f"Final Ground-State Energy: {final_energy:.5f} Ha")
print(f"Final Mean: {final_mean:.5f}")
print(f"Final Variance: {final_variance:.5f}")

#plot convergence curve
plt.figure(figsize=(10, 5))
plt.plot(df['step'], df['energy'], label='FermiNet Energy', color='#9966FF')

plt.axhline(y=-1.1357, color='r', linestyle='--', label='Exact Energy (-1.1357 Ha)')

#x axis tweaks
max_step = df['step'].max()
plt.xlim(0, max_step)
tick_spacing = 500 if max_step <= 5000 else 1000
plt.xticks(np.arange(0, max_step + 1, tick_spacing))

plt.xlabel('Training Step')
plt.ylabel('Energy (Hartrees)')
plt.title('FermiNet H2 Energy Optimization')
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig('lattice_convergence_curve.png', dpi=300)
print("Convergence plot saved as 'lattice_convergence_curve.png'!")
