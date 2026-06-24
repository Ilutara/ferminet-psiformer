import sys
import numpy as np
from absl import logging
from ferminet.utils import system
from ferminet import base_config
from ferminet import train

logging.get_absl_handler().python_handler.stream = sys.stdout
logging.set_verbosity(logging.INFO)

cfg = base_config.default()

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
train.train(cfg) #--!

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
plt.plot(df['step'], df['energy'], label=f'{cfg.network.network_type.capitalize()} WSe2', color='#00CC99')
plt.xlabel('Training Step')
plt.ylabel('Energy (Hartrees)')
plt.title(f'Periodic WSe2 Energy Optimization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('wse2_convergence_curve.png', dpi=300)
print("Convergence plot saved as 'wse2_convergence_curve.png'!")
