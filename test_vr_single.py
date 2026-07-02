import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# CONFIGURATION TEST BENCH (TRULY ISOLATED)
# =====================================================================
SYSTEM = 'H2'      
theta = 0.5        # Twist angle in radians
c = 1.5            # Wall scaling constant
V_0 = 2.0          # Peak strength of the isolated central pocket

# Define 2D spatial coordinate grid (x, y) across the origin (0,0)
grid_range = np.linspace(-6.0, 6.0, 500)
X, Y = np.meshgrid(grid_range, grid_range)
R = np.sqrt(X**2 + Y**2)  # Distance from absolute origin (r=0)
# =====================================================================

# 1. Setup molecule parameters
atom_coords = np.array([[-0.7, 0.0], [0.7, 0.0]]) 
charges = np.array([1.0, 1.0])
alpha = np.linalg.norm(atom_coords[0] - atom_coords[1]) # 1.4 Bohr

# 2. Derive dimensions from the physical moiré scale
a_moire = alpha / theta 

# Set the pocket width so it matches the size of the central puddle in your image
sigma_pocket = a_moire * 0.4  
# Position the confinement wall right at the edge of this isolated pocket
a_wall_boundary = a_moire * 0.85

# 3. Calculate Potential Components
# Component A: Truly Isolated Central Pocket (No infinite lattice neighbors!)
v_r = V_0 * np.exp(-(R**2) / (2 * sigma_pocket**2))

# Component B: Cubic Soft Wall Container
v_wall = c * (R / a_wall_boundary)**3

# Component C: Coulomb potential from the isolated H2 molecule
v_coulomb = np.zeros_like(X)
for coord, charge in zip(atom_coords, charges):
    v_coulomb += -charge / np.sqrt((X - coord[0])**2 + (Y - coord[1])**2 + 0.05)

# Total isolated potential field
v_total = v_coulomb + v_r + v_wall

# =====================================================================
# 4. 1D Cross-Sections (y = 0)
# =====================================================================
x_line = grid_range
r_line = np.abs(x_line)

v_r_1d = V_0 * np.exp(-(x_line**2) / (2 * sigma_pocket**2))
v_wall_1d = c * (r_line / a_wall_boundary)**3

v_coulomb_1d = np.zeros_like(x_line)
for coord, charge in zip(atom_coords, charges):
    v_coulomb_1d += -charge / np.sqrt((x_line - coord[0])**2 + (0.0 - coord[1])**2 + 0.05)

v_total_1d = v_coulomb_1d + v_r_1d + v_wall_1d

# =====================================================================
# GENERATE PLOTS (3-Panel Layout)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='black')

# Panel 1: Isolated 2D Central Well
ax1 = axes[0]
ax1.set_facecolor('black')
contour1 = ax1.contourf(X, Y, v_r, levels=50, cmap='plasma')
cbar1 = fig.colorbar(contour1, ax=ax1)
cbar1.ax.tick_params(colors='white')

wall_circle = plt.Circle((0, 0), a_wall_boundary, color='#FF4500', fill=False, linestyle='--', linewidth=2.5, label='Confinement Wall')
ax1.add_patch(wall_circle)
ax1.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5, label='H2 Nuclei')
ax1.set_title("Isolated 2D Local Well Profile", color='white', fontsize=12)
ax1.set_xlabel('x (Bohr)', color='white')
ax1.set_ylabel('y (Bohr)', color='white')
ax1.tick_params(colors='white')
ax1.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='lower left')
ax1.grid(True, color='gray', alpha=0.15)

# Panel 2: Total 2D Potential Landscape
ax2 = axes[1]
ax2.set_facecolor('black')
v_total_clipped = np.clip(v_total, np.percentile(v_total, 2), np.percentile(v_total, 95))
contour2 = ax2.contourf(X, Y, v_total_clipped, levels=50, cmap='inferno')
cbar2 = fig.colorbar(contour2, ax=ax2)
cbar2.ax.tick_params(colors='white')

wall_circle2 = plt.Circle((0, 0), a_wall_boundary, color='#FF4500', fill=False, linestyle='--', linewidth=2.5)
ax2.add_patch(wall_circle2)
ax2.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5)
ax2.set_title("Total 2D Energy Landscape", color='white', fontsize=12)
ax2.set_xlabel('x (Bohr)', color='white')
ax2.tick_params(colors='white')
ax2.grid(True, color='gray', alpha=0.15)

# Panel 3: 1D Cross-Section (Perfectly flat basin layout)
ax3 = axes[2]
ax3.set_facecolor('black')
ax3.plot(x_line, v_total_1d, color='white', linewidth=2.5, label='Total Potential')
ax3.plot(x_line, v_wall_1d, color='#FF4500', linestyle='--', linewidth=2.5, label='Cubic Wall')
ax3.plot(x_line, v_r_1d, color='cyan', linestyle=':', linewidth=1.5, alpha=0.7, label='Local Well $V_r$')

ax3.axvline(x=-a_wall_boundary, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=a_wall_boundary, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=0, color='#FF4500', linestyle=':', alpha=0.3)

ax3.set_title("1D Clean Isolated Cut ($y=0$)", color='white', fontsize=12)
ax3.set_xlabel('Spatial position $x$ (Bohr)', color='white')
ax3.tick_params(colors='white')
ax3.grid(True, color='gray', alpha=0.2, linestyle='--')
ax3.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper center')
ax3.set_ylim(np.min(v_total_1d) - 1.5, V_0 * 3.5)

plt.suptitle(fr"Isolated Single $H_2$ Molecular Environment Bench | $a_{{wall}}$ = {a_wall_boundary:.2f} Bohr", color='white', fontsize=14)
plt.tight_layout()

filename = 'moire_truly_isolated_h2.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"Truly isolated single molecule bench saved as '{filename}'!")
