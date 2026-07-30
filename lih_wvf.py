import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"

import sys
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ferminet import base_config, train
from ferminet.utils import system

from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _device_put_replicated(x, devices):
    mesh = Mesh(np.array(devices), ('x',))
    sharding = NamedSharding(mesh, P())
    return jax.tree.map(lambda y: jax.device_put(y, sharding), x)

def _device_put_sharded(shards, devices):
    mesh = Mesh(np.array(devices), ('x',))
    sharding = NamedSharding(mesh, P('x'))
    if isinstance(shards, (list, tuple)):
        return jax.tree.map(lambda *xs: jax.device_put(jnp.stack(xs), sharding), *shards)
    return jax.device_put(shards, sharding)

jax.device_put_replicated = _device_put_replicated
jax.device_put_sharded = _device_put_sharded

# --- 1. SET UP THE SYSTEM & TRAIN MODEL ---
cfg = base_config.default()
cfg.optim.kfac.use_stage = False
cfg.optim.optimizer = 'adam'

# Isolated LiH System (Li at origin, H at bond length 3.015 Bohr)
cfg.system.molecule = [
    system.Atom('Li', (0.0, 0.0, 0.0)),
    system.Atom('H', (0.0, 0.0, 3.015))
]
cfg.system.electrons = (2, 2)  # 4 electrons total (2 up, 2 down)

# Small iteration count for quick run; increase for higher convergence accuracy
cfg.batch_size = 256
cfg.pretrain.iterations = 50
cfg.optim.iterations = 300

print("Training FermiNet on LiH...")
# Train the model and retrieve network params and log-wavefunction network
train_state, network, energy_history = train.train(cfg)
params = train_state.params

# The network call function signature: network.apply(params, pos, spins)
# Returns log(|psi|) and sign(psi)
signed_network = network.apply

# --- 2. COMPUTE REAL WAVEFUNCTION VALUES ---

# Define 2D Grid along XZ Plane (z = bond axis)
grid_res = 120
z_vals = np.linspace(-4.0, 4.0, grid_res)
x_vals = np.linspace(-4.0, 4.0, grid_res)
X, Z = np.meshgrid(x_vals, z_vals)

# Fixed positions for 3 electrons (e1 near Li, e2 near Li, e3 near H)
# Sweeping e4 across space to map out the density
e1_fixed = jnp.array([0.02, 0.0, 0.01])
e2_fixed = jnp.array([-0.02, 0.0, -0.01])
e3_fixed = jnp.array([0.0, 0.0, 3.00])
spins = jnp.array([1, 1, -1, -1])  # Spin configuration

# Evaluate 2D Slice
psi_2d = np.zeros((grid_res, grid_res))

print("Evaluating FermiNet wavefunction over 2D grid...")
for i in range(grid_res):
    # Batch evaluate rows across X axis for fixed Z[i]
    row_coords = []
    for j in range(grid_res):
        e4_pos = jnp.array([X[i, j], 0.0, Z[i, j]])
        pos_single = jnp.concatenate([e1_fixed, e2_fixed, e3_fixed, e4_pos])
        row_coords.append(pos_single)
    
    pos_batch = jnp.stack(row_coords)  # Shape: (grid_res, 12)
    
    # Run FermiNet forward pass to calculate log(|psi|)
    log_psi, sign = signed_network(params, pos_batch, spins)
    
    # Calculate unnormalized wave function value psi
    psi_row = sign * jnp.exp(log_psi)
    psi_2d[i, :] = np.array(psi_row)

# Normalize 2D slice
psi_2d_norm = np.abs(psi_2d) / np.max(np.abs(psi_2d))

# Evaluate 1D Slice along Z-axis (at x=0)
z_1d = np.linspace(-4.0, 4.0, 300)
psi_1d_coords = []
for z_val in z_1d:
    e4_pos = jnp.array([0.0, 0.0, z_val])
    pos_single = jnp.concatenate([e1_fixed, e2_fixed, e3_fixed, e4_pos])
    psi_1d_coords.append(pos_single)

pos_1d_batch = jnp.stack(psi_1d_coords)
log_psi_1d, sign_1d = signed_network(params, pos_1d_batch, spins)
psi_1d = np.array(sign_1d * jnp.exp(log_psi_1d))
psi_1d_norm = np.abs(psi_1d) / np.max(np.abs(psi_1d))


# --- 3. PLOT REAL CALCULATED RESULTS ---
plt.style.use('dark_background')
fig = plt.figure(figsize=(10, 7), dpi=120)
fig.suptitle('FermiNet · LiH Ground State (Calculated Model Values)', 
             fontsize=13, fontweight='bold', y=0.98)

gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.25)
ax_energy = fig.add_subplot(gs[0, :])
ax_1d     = fig.add_subplot(gs[1, 0])
ax_2d     = fig.add_subplot(gs[1, 1])

# Top Panel: Real Energy History
steps = np.arange(len(energy_history))
exact_energy = -8.0705

ax_energy.plot(steps, energy_history, color='#8a64d6', alpha=0.5, linewidth=0.8, label='Per-step energy')
ax_energy.axhline(y=exact_energy, color='#ff3355', linestyle='--', label=f'Exact: {exact_energy:.4f} Ha')
ax_energy.set_title('FermiNet Energy Convergence', fontsize=11, pad=6)
ax_energy.set_xlabel('Training step', fontsize=9)
ax_energy.set_ylabel('Energy (Hartrees)', fontsize=9)
ax_energy.grid(True, color='#2a2a3b', linestyle='--')
ax_energy.legend(loc='upper right', framealpha=0.3, fontsize=8)

# Bottom-Left Panel: Real 1D Psi
ax_1d.plot(z_1d, psi_1d_norm, color='#b06dff', linewidth=2)
ax_1d.axvline(x=0.0, color='#e0c345', linestyle=':', label='Li Nucleus')
ax_1d.axvline(x=3.015, color='#45e070', linestyle=':', label='H Nucleus')
ax_1d.set_title('1-D Wavefunction Slice $\psi(z)$\n$e_1$ scanned along z-axis', fontsize=10, pad=6)
ax_1d.set_xlabel('z (Bohr, bond axis)', fontsize=9)
ax_1d.set_ylabel('$\Psi$ (normalized)', fontsize=9)
ax_1d.grid(True, color='#2a2a3b', linestyle='--')

# Bottom-Right Panel: Real 2D Heatmap
im = ax_2d.imshow(psi_2d_norm, extent=[-4, 4, -4, 4], origin='lower', cmap='inferno', aspect='equal')
cbar = fig.colorbar(im, ax=ax_2d, fraction=0.046, pad=0.04)
cbar.set_label('$\Psi$ (normalized)', rotation=270, labelpad=12, fontsize=8)

ax_2d.scatter(0, 0, color='#e0c345', s=30, edgecolors='white', label='Li')
ax_2d.scatter(3.015, 0, color='#45e070', s=25, edgecolors='white', label='H')
ax_2d.text(0, 0.25, 'Li', color='white', fontsize=8, ha='center')
ax_2d.text(3.015, 0.25, 'H', color='white', fontsize=8, ha='center')
ax_2d.set_title('2-D Wavefunction Slice $|\psi(x, z)|$\nxz plane', fontsize=10, pad=6)
ax_2d.set_xlabel('z (Bohr, bond axis)', fontsize=9)
ax_2d.set_ylabel('x (Bohr)', fontsize=9)

plt.tight_layout()
plt.savefig('lih_wavefunction.png', dpi=150, bbox_inches='tight')
print("Successfully evaluated model and saved lih_wavefunction.png!")
