import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# CONFIGURATION TEST BENCH
# =====================================================================
SYSTEM = 'H2'      # Toggle between 'H2' or 'C'
theta = 0.5        # Twist angle in radians
c = 1.5            # Soft wall scaling constant
V = 2.0            # Moiré potential amplitude strength
phi = 0.0          # Phase offset set to 0

# Define 2D spatial coordinate grid (x, y) across the origin (0,0)
grid_range = np.linspace(-6.0, 6.0, 400)
X, Y = np.meshgrid(grid_range, grid_range)
R = np.sqrt(X**2 + Y**2)  # Distance from absolute origin (r=0)
# =====================================================================

# 1. Setup system parameters and calculate alpha (interatomic distance)
if SYSTEM == 'H2':
    # Two Hydrogen nuclei positioned on the x-axis for 2D tracking
    atom_coords = np.array([[-0.7, 0.0], [0.7, 0.0]]) 
    charges = np.array([1.0, 1.0])
    alpha = np.linalg.norm(atom_coords[0] - atom_coords[1]) # 1.4 Bohr
    title_label = fr"$H_2$ Moiré Environment ($\alpha$ = {alpha:.1f} Bohr)"
    
elif SYSTEM == 'C':
    # Single Carbon atom sitting exactly at the origin
    atom_coords = np.array([[0.0, 0.0]])
    charges = np.array([6.0])
    alpha = 2.0 
    title_label = fr"Carbon Atom Moiré Environment ($\alpha$ baseline = {alpha:.1f} Bohr)"

# 2. Calculate the moiré scale and reciprocal lattice vector magnitude (g)
a_moire = alpha / theta 
g = (4.0 * np.pi) / (np.sqrt(3.0) * a_moire)

# 3. Define the three 2D hexagonal Reciprocal Vectors (G1, G2, G3)
G1 = np.array([0.0, g])
G2 = np.array([-np.sqrt(3.0)/2.0 * g, -0.5 * g])
G3 = np.array([jnp := np.sqrt(3.0)/2.0 * g, -0.5 * g])

# 4. Calculate the separate Potential Components across our 2D grid
# Component A: V_wall = c * (r / a_moire)^3
v_wall = c * (R / a_moire)**3

# Component B: V_r = V * sum(cos(G_i * r + phi))
term1 = np.cos(X * G1[0] + Y * G1[1] + phi)
term2 = np.cos(X * G2[0] + Y * G2[1] + phi)
term3 = np.cos(X * G3[0] + Y * G3[1] + phi)
v_r = V * (term1 + term2 + term3)

# Component C: Base Coulomb potential from the atoms
v_coulomb = np.zeros_like(X)
for coord, charge in zip(atom_coords, charges):
    # Epsilon smoothing (0.05) avoids division by zero directly on the nucleus coordinates
    v_coulomb += -charge / np.sqrt((X - coord[0])**2 + (Y - coord[1])**2 + 0.05)

# Total Potential Field Landscape
v_total = v_coulomb + v_r + v_wall

# ------------ 1D graph -----------------
x_line = grid_range
r_line = np.abs(x_line)

# 1D Soft wall line
v_wall_1d = c * (r_line / a_moire)**3

# 1D Moiré line evaluated along y=0
term1_1d = np.cos(x_line * G1[0] + phi)
term2_1d = np.cos(x_line * G2[0] + phi)
term3_1d = np.cos(x_line * G3[0] + phi)
v_r_1d = V * (term1_1d + term2_1d + term3_1d)

# 1D Coulomb line
v_coulomb_1d = np.zeros_like(x_line)
for coord, charge in zip(atom_coords, charges):
    v_coulomb_1d += -charge / np.sqrt((x_line - coord[0])**2 + (0.0 - coord[1])**2 + 0.05)

v_total_1d = v_coulomb_1d + v_r_1d + v_wall_1d


# =====================================================================
# GENERATE PLOTS
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='black')

# Left Plot: The Moiré Potential grid + Wall boundary circle
ax1 = axes[0]
ax1.set_facecolor('black')
contour1 = ax1.contourf(X, Y, v_r, levels=50, cmap='plasma')
cbar1 = fig.colorbar(contour1, ax=ax1)
cbar1.ax.tick_params(labelsize=10, colors='white')
cbar1.set_label(label=r'Background Moiré Field $V(\mathbf{r})$', color='white')

# Overlay the soft wall containment circle at r = a_moire
wall_circle = plt.Circle((0, 0), a_moire, color='#FF4500', fill=False, linestyle='--', linewidth=2.5, label=r'$a_{moire}$ Isolation Boundary')
ax1.add_patch(wall_circle)
ax1.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5, label='Nuclei')

ax1.set_title("Background Moiré Superlattice & Wall Boundary", color='white', fontsize=12)
ax1.set_xlabel('x (Bohr)', color='white')
ax1.set_ylabel('y (Bohr)', color='white')
ax1.tick_params(colors='white')
ax1.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='lower left')
ax1.grid(True, color='gray', alpha=0.15)

# Right Plot: The Total Combined Potential (The landscape the network optimizes in)
ax2 = axes[1]
ax2.set_facecolor('black')
# Clip values slightly to prevent the deep atomic core singularity from blowing out color contrast
v_total_clipped = np.clip(v_total, np.percentile(v_total, 5), np.max(v_total))
contour2 = ax2.contourf(X, Y, v_total_clipped, levels=50, cmap='inferno')
cbar2 = fig.colorbar(contour2, ax=ax2)
cbar2.ax.tick_params(labelsize=10, colors='white')
cbar2.set_label(label='Total Potential Energy Scale', color='white')

# Overlay same markers
wall_circle2 = plt.Circle((0, 0), a_moire, color='#FF4500', fill=False, linestyle='--', linewidth=2.5)
ax2.add_patch(wall_circle2)
ax2.scatter(atom_coords[:, 0], atom_coords[:, 1], color='white', edgecolor='black', s=80, zorder=5)

ax2.set_title("Total Combined Potential Landscape ($V_{coulomb} + V_r + V_{wall}$)", color='white', fontsize=12)
ax2.set_xlabel('x (Bohr)', color='white')
ax2.set_ylabel('y (Bohr)', color='white')
ax2.tick_params(colors='white')
ax2.grid(True, color='gray', alpha=0.15)

plt.suptitle(fr"{title_label} | $\theta$ = {theta} rad | $a_{{moire}}$ = {a_moire:.2f} Bohr", color='white', fontsize=14)
plt.tight_layout()

#panel3
ax3 = axes[2]
ax3.set_facecolor('black')

# Plot lines
ax3.plot(x_line, v_total_1d, color='white', linewidth=2.5, label=r'Total Potential ($V_{coulomb} + V_r + V_{wall}$)')
ax3.plot(x_line, v_wall_1d, color='#FF4500', linestyle='--', linewidth=2.5, label=r'$V_{wall} = c(r/a_{moire})^3$')
ax3.plot(x_line, v_r_1d, color='cyan', linestyle=':', linewidth=1.5, alpha=0.7, label=r'Moiré Component $V_r$')

# Vertical guidelines at boundaries
ax3.axvline(x=-a_moire, color='gray', linestyle=':', alpha=0.5)
ax3.axvline(x=a_moire, color='gray', linestyle=':', alpha=0.5)
ax3.text(a_moire + 0.1, np.max(v_wall_1d) * 0.5, r'$a_{moire}$ boundary', color='white', alpha=0.7)

# Label the center origin
ax3.axvline(x=0, color='#FF4500', linestyle=':', alpha=0.3)
ax3.text(0.1, np.min(v_total_1d) * 0.9, 'r = 0\norigin', color='#FF4500', fontsize=10)

ax3.set_title("1D Cross-Section Slice ($y=0$)", color='white', fontsize=12)
ax3.set_xlabel('Spatial position $x$ (Bohr)', color='white')
ax3.set_ylabel('Potential Energy', color='white')
ax3.tick_params(colors='white')
ax3.grid(True, color='gray', alpha=0.2, linestyle='--')
ax3.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper center', fontsize=9)

# Clean dynamic y-limits matching the reference style bounding box
ax3.set_ylim(np.min(v_total_1d) - 1.5, np.max(v_wall_1d) + 2.0)

plt.suptitle(fr"{title_label} | $\theta$ = {theta} rad | $a_{{moire}}$ = {a_moire:.2f} Bohr", color='white', fontsize=14)
plt.tight_layout()

filename = f'moire_test_landscape_{SYSTEM.lower()}.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"2D validation plots generated successfully as '{filename}'!")
