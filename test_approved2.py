import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from ferminet.hamiltonian import local_energy
from ferminet.networks import FermiNetData

# =====================================================================
# CONFIGURATION TEST BENCH
# =====================================================================
#SYSTEM = 'H2'
#SYSTEM = 'H'  
#SYSTEM = 'He'  
#SYSTEM = 'Li'
SYSTEM = 'LiH'
LATTICE_MODE = True  
theta = 0.5          

grid_range = np.linspace(-6.0, 6.0, 400)
X, Y = np.meshgrid(grid_range, grid_range)
x_line = grid_range

if SYSTEM == 'H2':
    atom_coords = np.array([[-0.7, 0.0], [0.7, 0.0]]) 
    charges = np.array([1.0, 1.0])
    alpha = np.linalg.norm(atom_coords[0] - atom_coords[1]) 
    a_moire = alpha / theta 
    title_label = fr"Isolated Single $H_2$ in Moiré Well ($\alpha$ = {alpha:.1f} Bohr)"
elif SYSTEM == 'H':
    atom_coords = np.array([0.0, 0.0])
    charges = np.array([1.0])
    alpha = 1.4 
    title_label = fr"Isolated Single $H$ in Moiré Well ($\alpha$ = {alpha:.1f} Bohr)"

    sigma_H = 1.0
    electron_density_2d = (1.0 / (np.pi * sigma_H**2)) * np.exp(-(X**2 + Y**2) / sigma_H**2)
elif SYSTEM == 'He':
    atom_coords = np.array([0.0, 0.0])
    charges = np.array([2.0])
    alpha = 1.25 
    title_label = fr"Isolated Single $He$ in Moiré Well ($\alpha$ = {alpha:.1f} Bohr)"

    sigma_1s = 0.7 
    electron_density_2d = 2.0 * (1.0 / (np.pi * sigma_1s**2)) * np.exp(-(X**2 + Y**2) / sigma_1s**2)
elif SYSTEM == 'Li':
    atom_coords = np.array([0.0, 0.0])
    charges = np.array([3.0])
    alpha = 3.0 
    title_label = fr"Isolated Single $Li$ in Moiré Well ($\alpha$ = {alpha:.1f} Bohr)"

    sigma_core = 2.69 #0.60  
    sigma_val = 1.28 #2.20 
    rho_core = 2.0 * (1.0 / (np.pi * sigma_core**2)) * np.exp(-(X**2 + Y**2) / sigma_core**2)
    rho_val  = 1.0 * (1.0 / (np.pi * sigma_val**2))  * np.exp(-(X**2 + Y**2) / sigma_val**2)
    electron_density_2d = rho_core + rho_val
elif SYSTEM == 'LiH':
    atom_coords = np.array([[-1.5, 0.0], [1.5, 0.0]]) 
    charges = np.array([3.0, 1.0])
    alpha = np.linalg.norm(atom_coords[0] - atom_coords[1]) 
    a_moire = alpha / theta 
    title_label = fr"Isolated Single $LiH$ in Moiré Well ($\alpha$ = {alpha:.1f} Bohr)"
    
    num_electrons = 4
    rho_li_core = 2.0 * (1.0 / (np.pi * 0.4**2)) * np.exp(-((X - atom_coords[0,0])**2 + (Y - atom_coords[0,1])**2) / 0.4**2)
    rho_bond = 2.0 * (1.0 / (np.pi * 0.9**2)) * np.exp(-((X - 0.2)**2 + (Y - 0.0)**2) / 0.9**2)
    electron_density_2d = rho_li_core + rho_bond

a_moire = alpha / theta 
#atom_coords_3d = np.array([[coord[0], coord[1], 0.0] for coord in atom_coords])
atom_coords_clean = np.atleast_2d(atom_coords)
atom_coords_3d = np.zeros((atom_coords_clean.shape[0], 3))
atom_coords_3d[:, :2] = atom_coords_clean

# =====================================================================
# FETCH LIVE BACKGROUND BACKGROUND FROM LOCAL_ENERGY
# =====================================================================
def dummy_wavefunction(params, pos, spins, atoms, charges):
    return jnp.array(1.0), jnp.array(0.0)

energy_fn = local_energy(f=dummy_wavefunction, charges=jnp.array(charges), nspins=[1, 1], lattice=LATTICE_MODE) #LOCAL ENERGY CALLED

def evaluate_local_energy_background(pos_2d):
    pos_3d = jnp.array([pos_2d[0], pos_2d[1], 0.0])
    mock_data = FermiNetData(
        positions=pos_3d, spins=jnp.array([0, 1]), atoms=jnp.array(atom_coords_3d), charges=jnp.array(charges)
    )
    # Returns exactly (v_r + v_wall) from file
    bg_val, _ = energy_fn(None, None, mock_data)
    return bg_val

batched_eval = jax.vmap(evaluate_local_energy_background)


#sum
print("Pulling 2D and 1D data directly from local_energy...")
coords_2d_flat = jnp.array(np.stack([X.ravel(), Y.ravel()], axis=-1))
v_background_2d = np.array(batched_eval(coords_2d_flat)).reshape(X.shape) #* -1.0

coords_1d_flat = jnp.array(np.stack([x_line, np.zeros_like(x_line)], axis=-1))
v_background_1d = np.array(batched_eval(coords_1d_flat))

# =====================================================================
# INJECT COULOMB DIRECTLY ONTO THE RETURNED ARRAYS
# =====================================================================
charges_clean = np.atleast_1d(charges)
atom_coords_clean = np.atleast_2d(atom_coords)

v_coulomb_2d = np.zeros_like(X)
for coord, charge in zip(atom_coords_clean, charges_clean):
    v_coulomb_2d += -charge / np.sqrt((X - coord[0])**2 + (Y - coord[1])**2 + 0.05)

v_coulomb_1d = np.zeros_like(x_line)
for coord, charge in zip(atom_coords_clean, charges_clean):
    v_coulomb_1d += -charge / np.sqrt((x_line - coord[0])**2 + (0.0 - coord[1])**2 + 0.05)

# Total potential combines code's live output with the Coulomb overlay
v_total_2d = v_background_2d 
v_total_1d = v_background_1d 

# Separate isolated moiré for 1D visualization to match image_b00708.jpg
g = (4.0 * np.pi) / (np.sqrt(3.0) * a_moire)
v_r_1d = -2.0 * (np.cos(x_line * 0.0) + np.cos(x_line * (-np.sqrt(3.0)/2.0 * g)) + np.cos(x_line * (np.sqrt(3.0)/2.0 * g)))
v_wall_1d = 12.0 * (np.abs(x_line) / a_moire)**6

#new
dx = grid_range[1] - grid_range[0]
v_ee_2d = np.zeros_like(X)

# Subsample grid for fast integration over the density kernel
sub = slice(0, None, 4)
X_sub, Y_sub, rho_sub = X[sub, sub], Y[sub, sub], electron_density_2d[sub, sub]
dA = (4 * dx)**2

for i in range(X_sub.shape[0]):
    for j in range(X_sub.shape[1]):
        r_diff = np.sqrt((X - X_sub[i, j])**2 + (Y - Y_sub[i, j])**2 + 0.1)
        v_ee_2d += (rho_sub[i, j] * dA) / r_diff

v_ee_1d = v_ee_2d[len(grid_range)//2, :]  # 1D slice along y=0
rho_1d = electron_density_2d[len(grid_range)//2, :]

#v_total_1d = v_r_1d + v_wall_1d
v_total_2d = v_background_2d + v_ee_2d
v_total_1d = v_r_1d + v_wall_1d + v_ee_1d

# =====================================================================
# PLOT RECREATION
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='black')

# Panel 1: 2D Background Pattern
ax1 = axes[0]
ax1.set_facecolor('black')
contour1 = ax1.contourf(X, Y, v_background_2d, levels=50, cmap='plasma')
cbar1 = fig.colorbar(contour1, ax=ax1)
cbar1.ax.tick_params(colors='white')
ax1.add_patch(plt.Circle((0, 0), alpha, color='#FF4500', fill=False, linestyle='--', linewidth=2.5, label=r'Boundary'))
ax1.scatter(atom_coords_clean[:, 0], atom_coords_clean[:, 1], color='white', edgecolor='black', s=80, zorder=5)
ax1.set_title("2D Background Moiré Pattern", color='white')
ax1.tick_params(colors='white')

# Panel 2: 2D Total Combined Potential
ax2 = axes[1]
ax2.set_facecolor('black')
v_total_clipped = np.clip(v_total_2d, np.percentile(v_total_2d, 5), np.max(v_total_2d))
contour2 = ax2.contourf(X, Y, v_total_clipped, levels=50, cmap='inferno')
cbar2 = fig.colorbar(contour2, ax=ax2)
cbar2.ax.tick_params(colors='white')
ax2.contour(X, Y, electron_density_2d, levels=4, colors='cyan', alpha=0.6)
ax2.add_patch(plt.Circle((0, 0), alpha, color='#FF4500', fill=False, linestyle='--', linewidth=2.5))
ax2.scatter(atom_coords_clean[:, 0], atom_coords_clean[:, 1], color='white', edgecolor='black', s=80, zorder=5)
ax2.set_title(r"2D Total Potential ($V_r + V_{wall}$)", color='white')
ax2.tick_params(colors='white')

# Panel 3: 1D Cross-Section Slices
ax3 = axes[2]
ax3.set_facecolor('black')
ax3.plot(x_line, v_total_1d, color='white', linewidth=2.5, label='Total Potential')
ax3.plot(x_line, v_wall_1d, color='#FF4500', linestyle='--', linewidth=2.5, label=r'$V_{wall} = c(r/a_{moire})^6$')
ax3.plot(x_line, v_r_1d, color='cyan', linestyle=':', linewidth=1.5, alpha=0.7, label=r'Moiré $V_r$')
ax3.plot(x_line, v_ee_1d, color='yellow', linestyle='-.', label=r'$V_{ee}$')

# Twin axis for electron density overlay
ax3_twin = ax3.twinx()
#ax3_twin.plot(x_line, rho_1d, color='#00FF00', linestyle=':', label=r'$\rho(x)$')
ax3_twin.set_ylabel(r'Density $\rho(x)$', color='white')##00FF7F') #
ax3_twin.tick_params(colors='white')##00FF00') #
ax3_twin.set_ylim(0, np.max(rho_1d) * 2.0) #

ax3.axvline(x=-a_moire, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=a_moire, color='gray', linestyle=':', alpha=0.5)
#ax3.axvline(x=-alpha, color='gray', linestyle=':', alpha=0.5)dd\
#ax3.axvline(x=alpha, color='gray', linestyle=':', alpha=0.5)
ax3.text(a_moire + 0.1, 7.5, r'$a_{moire}$', color='white', alpha=0.7)
ax3.axvline(x=0, color='#FF4500', linestyle=':', alpha=0.3)

ax3.set_title("1D Cross-Section Slice ($y=0$)", color='white')
ax3.grid(True, color='gray', alpha=0.2, linestyle='--')
#ax3.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper right', fontsize=9)
ax3.set_ylim(-8.0, 15.0)
ax3.tick_params(colors='white')


lines_1, labels_1 = ax3.get_legend_handles_labels()
lines_2, labels_2 = ax3_twin.get_legend_handles_labels()
ax3.legend(lines_1 + lines_2, labels_1 + labels_2, facecolor='black', edgecolor='white', labelcolor='white', loc='upper right', fontsize=8)

plt.suptitle(fr"{title_label} | $\theta$ = {theta} rad | Live Function Tracking", color='white', fontsize=14)
plt.tight_layout()

filename = f'moire_potential_{SYSTEM.lower()}_ee.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"Plot drawn using live local_energy calls: saved to '{filename}'")
