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
cfg.system.electrons = (4,2)  # (alpha electrons, beta electrons)
cfg.system.molecule = [system.Atom('C', (0, 0, 0))]

# Model (Ferminet or Psiformer)
#cfg.network.network_type = 'psiformer'

# Set training parameters
cfg.batch_size = 512
cfg.pretrain.iterations = 2000 #default: 1000
cfg.optim.iterations = 1000 #default: 1000000

# Checkpoints
cfg.log.save_frequency = 2000
cfg.log.save_checkpoints = True
cfg.log.restore_path = None

train.train(cfg) #---!

#----------------------------------
#do stuff
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

logs_dir = Path("logs")

# Get the most recently modified ferminet_* directory
latest_run = max(
    (d for d in logs_dir.iterdir() if d.is_dir() and d.name.startswith("ferminet_")),
    key=lambda d: d.stat().st_mtime,
)

csv_path = latest_run / "train_stats.csv"

df = pd.read_csv(csv_path)

final_energy = df['energy'].iloc[-1]
final_mean = df['ewmean'].iloc[-1]
final_variance = df['ewvar'].iloc[-1]

print(f"Final Ground-State Energy: {final_energy:.5f} Ha")
print(f"Final Mean: {final_mean:.5f}")
print(f"Final Variance: {final_variance:.5f}")

#plot convergence curve
plt.figure(figsize=(10, 5))
plt.plot(df['step'], df['energy'], label='FermiNet Energy', color='#9966FF')
#plt.plot(df['step'], df['ewmean'], label='FermiNet Energy Mean', color='#CC66FF')

plt.axhline(y=-37.84446, color='r', linestyle='--', label='Exact Energy (-37.84446 Ha)')

#x axis tweaks
plt.xlabel('Training Step')
plt.ylabel('Energy (Hartrees)')
plt.title(f'{cfg.network.network_type.capitalize()} C Energy Optimization')
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig('c_convergence_curve.png', dpi=300)
print("Convergence plot saved as 'c_convergence_curve.png'!")



