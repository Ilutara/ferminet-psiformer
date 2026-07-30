import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# CONFIGURATION TEST BENCH: CARBON (C, Z=6)
# =====================================================================
SYSTEM = 'C'       
num_electrons = 6
atom_coords = np.array([[0.0, 0.0]])  # Centered single Carbon atom
charges = np.array([6.0])

theta = 0.5        # Twist angle in radians
c = 1.5            # Wall scaling constant
alpha = 1.4        # Bond/lattice parameter in Bohr
a_moire = alpha / theta  # Moiré superlattice constant (~2.8 Bohr)

# Define 2D spatial coordinate grid (x, y) across origin
grid_range = np.linspace(-6.0, 6.0, 500)
X, Y = np.meshgrid(grid_range, grid_range)
R = np.sqrt(X**2 + Y**2)

# =====================================================================
# 1. CARBON MULTI-SHELL ELECTRON DENSITY rho(x, y)
# Clementi-Raimondi Z_eff: Z_1s = 5.67, Z_2s/2p = 3.22
# =====================================================================
sigma_1s = 1.0 / 5.67      # ~0.176 Bohr (2 core 1s electrons)
sigma_2p = 2.0 / 3.22      # ~0.621 Bohr (4 valence 2s/2p electrons)

rho_1s = 2.0 * (1.0 / (np.pi * sigma_1s**2)) * np.exp(-(X**2 + Y**2) / sigma_1s**2)
rho_2p = 4.0 * (1.0 / (np.pi * sigma_2p**2)) * np.exp(-(X**2 + Y**2) / sigma_2p**2)
electron_density_2d = rho_1s + rho_2p

# =====================================================================
# 2. CALCULATE POTENTIAL COMPONENTS
# =====================================================================
# Component A: 2D Hexagonal Moiré Superlattice Potential V_r
k_m = 2 * np.pi / a_moire
v_r = -2.0 * (np.cos(k_m * X) + 
              np.cos(k_m * (X * np.cos(np.pi/3) + Y * np.sin(np.pi/3))) + 
              np.cos(k_m * (X * np.cos(np.pi/3) - Y * np.sin(np.pi/3))))

# Component B: Soft-Wall Confinement Container V_wall (Power of 6)
v_wall = c * (R / a_moire)**6

# Component C: Hartree Repulsion Potential V_ee from Electron Cloud rho(r)
dx = grid_range[1] - grid_range[0]
v_ee_2d = np.zeros_like(X)

sub = slice(0, None, 4)  # Subsample for integration speed
X_sub, Y_sub, rho_sub = X[sub, sub], Y[sub, sub], electron_density_2d[sub, sub]
dA = (4 * dx)**2

for i in range(X_sub.shape[0]):
    for j in range(X_sub.shape[1]):
        r_diff = np.sqrt((X - X_sub[i, j])**2 + (Y - Y_sub[i, j])**2 + 0.1)
        v_ee_2d += (rho_sub[i, j] * dA) / r_diff

# Total Effective Local Potential
v_total = v_r + v_wall + v_ee_2d

# =====================================================================
# 3. 1D CROSS-SECTIONS (y = 0)
# =====================================================================
x_line = grid_range
v_r_1d = v_r[len(grid_range)//2, :]
v_wall_1d = v_wall[len(grid_range)//2, :]
v_ee_1d = v_ee_2d[len(grid_range)//2, :]
v_total_1d = v_total[len(grid_range)//2, :]

# =====================================================================
# 4. GENERATE PLOTS (3-Panel Layout)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='black')

# Panel 1: Periodic 2D Moiré Lattice
ax1 = axes[0]
ax1.set_facecolor('black')
contour1 = ax1.contourf(X, Y, v_r, levels=50, cmap='plasma')
cbar1 = fig.colorbar(contour1, ax=ax1)
cbar1.ax.tick_params(colors='white')

wall_circle = plt.Circle((0, 0), a_moire, color='#FF4500', fill=False, linestyle='--', linewidth=2.5, label=r'Moiré $a_{moire}$')
ax1.add_patch(wall_circle)
ax1.scatter(atom_coords[:, 0], atom_coords[:, 1], color='cyan', edgecolor='black', s=100, zorder=5, label='C Nucleus')
ax1.set_title("2D Moiré Superlattice Potential $V_r$", color='white', fontsize=12)
ax1.set_xlabel('x (Bohr)', color='white')
ax1.set_ylabel('y (Bohr)', color='white')
ax1.tick_params(colors='white')
ax1.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='lower left')
ax1.grid(True, color='gray', alpha=0.15)

# Panel 2: Total 2D Potential Landscape
ax2 = axes[1]
ax2.set_facecolor('black')
v_total_clipped = np.clip(v_total, np.percentile(v_total, 1), np.percentile(v_total, 95))
contour2 = ax2.contourf(X, Y, v_total_clipped, levels=50, cmap='inferno')
cbar2 = fig.colorbar(contour2, ax=ax2)
cbar2.ax.tick_params(colors='white')

wall_circle2 = plt.Circle((0, 0), a_moire, color='#FF4500', fill=False, linestyle='--', linewidth=2.5)
ax2.add_patch(wall_circle2)
ax2.scatter(atom_coords[:, 0], atom_coords[:, 1], color='cyan', edgecolor='black', s=100, zorder=5)
ax2.set_title("Total 2D Potential Landscape ($V_{total}$)", color='white', fontsize=12)
ax2.set_xlabel('x (Bohr)', color='white')
ax2.tick_params(colors='white')
ax2.grid(True, color='gray', alpha=0.15)

# Panel 3: 1D Cross-Section (y = 0)
ax3 = axes[2]
ax3.set_facecolor('black')
ax3.plot(x_line, v_total_1d, color='white', linewidth=2.5, label='Total Potential')
ax3.plot(x_line, v_wall_1d, color='#FF4500', linestyle='--', linewidth=2.0, label=r'$V_{wall} = c(r/a_{moire})^6$')
ax3.plot(x_line, v_r_1d, color='cyan', linestyle=':', linewidth=1.5, alpha=0.8, label=r'Moiré $V_r$')
ax3.plot(x_line, v_ee_1d, color='yellow', linestyle='-.', linewidth=1.8, label=r'$V_{ee}$')

ax3.axvline(x=-a_moire, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=a_moire, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=0, color='#FF4500', linestyle=':', alpha=0.3)
ax3.text(a_moire + 0.1, 7.5, r'$a_{moire}$', color='white', alpha=0.7)

ax3.set_title("1D Cross-Section Slice ($y=0$)", color='white', fontsize=12)
ax3.set_xlabel('Spatial position $x$ (Bohr)', color='white')
ax3.tick_params(colors='white')
ax3.grid(True, color='gray', alpha=0.2, linestyle='--')
ax3.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper right', fontsize=9)
ax3.set_ylim(-8.0, 15.0)

plt.suptitle(fr"Isolated Single Carbon ($C$, $Z=6$) Bench | $a_{{moire}}$ = {a_moire:.2f} Bohr", color='white', fontsize=14)
plt.tight_layout()

filename = 'moire_truly_isolated_c.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"Carbon bench saved successfully as '{filename}'!")
