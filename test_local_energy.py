import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

# Direct imports from your repository structure
from ferminet.hamiltonian import local_energy
from ferminet.networks import FermiNetData

# =====================================================================
# SYSTEM CONFIGURATION
# =====================================================================
SYSTEM = 'H2'        
LATTICE_MODE = True  
theta = 0.5          

grid_range = np.linspace(-6.0, 6.0, 400)
X, Y = np.meshgrid(grid_range, grid_range)

if SYSTEM == 'H2':
    atom_coords = np.array([[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]]) # 3D vector specs
    charges = np.array([1.0, 1.0])
    alpha = np.linalg.norm(atom_coords[0] - atom_coords[1])
    title_label = fr"$H_2$ Moiré Environment ($\alpha$ = {alpha:.1f} Bohr)"
elif SYSTEM == 'C':
    atom_coords = np.array([[0.0, 0.0, 0.0]])
    charges = np.array([6.0])
    alpha = 2.0 
    title_label = f"Carbon Atom Moiré Environment"

a_moire = alpha / theta
current_boundary = a_moire if LATTICE_MODE else (a_moire * 0.85)

# Flat arrays for fast JAX evaluation
coords_2d_flat = jnp.array(np.stack([X.ravel(), Y.ravel(), np.zeros_like(X.ravel())], axis=-1))
coords_1d_flat = jnp.array(np.stack([grid_range, np.zeros_like(grid_range), np.zeros_like(grid_range)], axis=-1))

# =====================================================================
# INITIALIZE TWO INSTANCES OF YOUR NATIVE LOCAL_ENERGY
# =====================================================================
def dummy_wavefunction(params, pos, spins, atoms, charges):
    return jnp.array(1.0), jnp.array(0.0)

# 1. Total energy calculator (with real atoms)
total_energy_fn = local_energy(
    f=dummy_wavefunction, charges=jnp.array(charges), nspins=[1, 1], lattice=LATTICE_MODE
)

# 2. Pure background extractor (by feeding it 0 charges)
bg_energy_fn = local_energy(
    f=dummy_wavefunction, charges=jnp.zeros_like(jnp.array(charges)), nspins=[1, 1], lattice=LATTICE_MODE
)

# =====================================================================
# VECTORIZED LIVE EVALUATION
# =====================================================================
def evaluate_all_potentials(pos):
    # Data struct for total landscape
    data_total = FermiNetData(
        positions=pos, spins=jnp.array([0, 1]), atoms=jnp.array(atom_coords), charges=jnp.array(charges)
    )
    # Data struct for background tracking (ghost atoms with 0 charge)
    data_bg = FermiNetData(
        positions=pos, spins=jnp.array([0, 1]), atoms=jnp.array(atom_coords), charges=jnp.zeros_like(jnp.array(charges))
    )
    
    v_total_val, _ = total_energy_fn(None, None, data_total)
    v_bg_val, _ = bg_energy_fn(None, None, data_bg)
    
    # Coulomb is cleanly isolated as the exact difference between them
    v_coul_val = v_total_val - v_bg_val
    
    return v_total_val, v_bg_val, v_coul_val

batched_eval = jax.vmap(evaluate_all_potentials)

print("Calculating full 2D grids directly from local_energy...")
v_tot_flat, v_bg_flat, _ = batched_eval(coords_2d_flat)
v_total = np.array(v_tot_flat).reshape(X.shape)
v_background_2d = np.array(v_bg_flat).reshape(X.shape)

print("Calculating 1D slice profiles directly from local_energy...")
v_total_1d, v_background_1d, v_coulomb_1d = batched_eval(coords_1d_flat)
v_total_1d = np.array(v_total_1d)
v_background_1d = np.array(v_background_1d)
v_coulomb_1d = np.array(v_coulomb_1d)

# =====================================================================
# PLOT GENERATION
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='black')

# Left Panel: Pure Background field directly out of local_energy
ax1 = axes[0]
ax1.set_facecolor('black')
contour1 = ax1.contourf(X, Y, v_background_2d, levels=50, cmap='plasma')
cbar1 = fig.colorbar(contour1, ax=ax1)
cbar1.ax.tick_params(colors='white')
ax1.add_patch(plt.Circle((0, 0), current_boundary, color='#FF4500', fill=False, linestyle='--', linewidth=2.5))
ax1.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5)
ax1.set_title("Background Field Layout (From local_energy)", color='white')
ax1.tick_params(colors='white')

# Center Panel: Total Potential Energy Surface directly out of local_energy
ax2 = axes[1]
ax2.set_facecolor('black')
v_total_clipped = np.clip(v_total, np.percentile(v_total, 5), np.max(v_total))
contour2 = ax2.contourf(X, Y, v_total_clipped, levels=50, cmap='inferno')
cbar2 = fig.colorbar(contour2, ax=ax2)
cbar2.ax.tick_params(colors='white')
ax2.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5)
ax2.set_title("Total Combined Potential (From local_energy)", color='white')
ax2.tick_params(colors='white')

# Right Panel: Mathematically Corrected 1D Slices from your function execution
ax3 = axes[2]
ax3.set_facecolor('black')
ax3.plot(grid_range, v_total_1d, color='white', linewidth=2.5, label='Total Potential')
ax3.plot(grid_range, v_background_1d, color='cyan', linestyle='--', linewidth=2.0, label='Background ($V_r + V_{wall}$)')
ax3.plot(grid_range, v_coulomb_1d, color='magenta', linestyle=':', linewidth=1.5, label='Coulomb Baseline')

ax3.axvline(x=-current_boundary, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=current_boundary, color='gray', linestyle=':', alpha=0.5)
ax3.set_title("1D Direct Cross-Section Cut ($y=0$)", color='white')
ax3.tick_params(colors='white')
ax3.grid(True, color='gray', alpha=0.2)
ax3.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper center')
ax3.set_ylim(np.min(v_total_1d) - 1.5, np.max(v_background_1d) + 5.0)

plt.suptitle(f"{title_label} | Pure local_energy Evaluation", color='white', fontsize=14)
plt.tight_layout()

filename = f'pure_local_energy_{SYSTEM.lower()}.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"Success! Clean validation plots saved directly to: '{filename}'")
